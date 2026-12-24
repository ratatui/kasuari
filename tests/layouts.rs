//! Large ratatui layouts that used to make the solver pivot forever or give wrong sizes.
//!
//! Many constraints tie in these, and the strengths are far enough apart to cause rounding errors.

use std::time::Duration;

use kasuari::WeightedRelation::{EQ, GE, LE};
use kasuari::{AddConstraintError, Expression, Solver, Strength, Variable};
use rstest::rstest;

/// Ratatui solves in hundredths of a cell.
const PRECISION: f64 = 100.0;

/// A gap between segments, or a segment, as its start and end.
type Span = (Variable, Variable);

fn size((start, end): Span) -> Expression {
    end - start
}

fn pairs<T: Copy>(items: &[T]) -> impl Iterator<Item = (T, T)> + '_ {
    let after = move |i| items[i + 1..].iter().map(move |right| (items[i], *right));
    (0..items.len()).flat_map(after)
}

/// The ratatui constraints of the same names.
#[derive(Clone, Copy)]
enum Segment {
    Min(f64),
    Max(f64),
    Length(f64),
    Percentage(f64),
    Fill(f64),
}
use Segment::{Fill, Length, Max, Min, Percentage};

struct Layout {
    segments: Vec<Segment>,
    spacing: f64,
    x: f64,
    width: f64,
    /// `Flex::SpaceEvenly` has a gap at each end. `Flex::SpaceBetween` doesn't.
    outer_gaps: bool,
}

impl Layout {
    /// Adds the same constraints as ratatui, in the same order, and returns the segment sizes.
    fn solve(&self) -> Result<Vec<f64>, AddConstraintError> {
        const SPACER_SIZE_EQ: Strength = Strength::REQUIRED.div_f64(10.0);
        const LIMIT: Strength = Strength::STRONG.mul_f64(100.0);
        const LENGTH_SIZE_EQ: Strength = Strength::STRONG.mul_f64(10.0);
        const PERCENTAGE_SIZE_EQ: Strength = Strength::STRONG;
        const MAX_SIZE_EQ: Strength = Strength::MEDIUM.mul_f64(10.0);
        const FILL_GROW: Strength = Strength::MEDIUM;
        const GROW: Strength = Strength::MEDIUM.div_f64(10.0);
        const SPACE_GROW: Strength = Strength::WEAK.mul_f64(10.0);
        const EMPTY: Strength = Strength::new(Strength::REQUIRED.value() - Strength::WEAK.value());

        let count = self.segments.len();
        let edges: Vec<_> = (0..count * 2 + 2).map(|_| Variable::new()).collect();
        let gaps: Vec<Span> = edges.chunks(2).map(|edge| (edge[0], edge[1])).collect();
        let segments: Vec<Span> = edges[1..]
            .chunks_exact(2)
            .map(|edge| (edge[0], edge[1]))
            .collect();
        let area = (edges[0], edges[edges.len() - 1]);
        let area_size = size(area);
        let mut solver = Solver::new();

        solver.add_constraint(area.0 | EQ(Strength::REQUIRED) | (self.x * PRECISION))?;
        solver.add_constraint(
            area.1 | EQ(Strength::REQUIRED) | ((self.x + self.width) * PRECISION),
        )?;
        for edge in &edges {
            solver.add_constraint(*edge | GE(Strength::REQUIRED) | area.0)?;
            solver.add_constraint(*edge | LE(Strength::REQUIRED) | area.1)?;
        }
        for (start, end) in &segments {
            solver.add_constraint(*start | LE(Strength::REQUIRED) | *end)?;
        }

        let growing_gaps = if self.outer_gaps {
            &gaps[..]
        } else {
            &gaps[1..count]
        };
        for (left, right) in pairs(growing_gaps) {
            solver.add_constraint(size(left) | EQ(SPACER_SIZE_EQ) | size(right))?;
        }
        for gap in growing_gaps {
            solver.add_constraint(size(*gap) | GE(SPACER_SIZE_EQ) | (self.spacing * PRECISION))?;
            solver.add_constraint(size(*gap) | EQ(SPACE_GROW) | area_size.clone())?;
        }
        if !self.outer_gaps {
            solver.add_constraint(size(gaps[0]) | EQ(EMPTY) | 0.0)?;
            solver.add_constraint(size(gaps[count]) | EQ(EMPTY) | 0.0)?;
        }

        for (segment, constraint) in segments.iter().zip(&self.segments) {
            let size = size(*segment);
            match *constraint {
                Min(min) => {
                    solver.add_constraint(size.clone() | GE(LIMIT) | (min * PRECISION))?;
                    solver.add_constraint(size | EQ(FILL_GROW) | area_size.clone())?;
                }
                Max(max) => {
                    solver.add_constraint(size.clone() | LE(LIMIT) | (max * PRECISION))?;
                    solver.add_constraint(size | EQ(MAX_SIZE_EQ) | (max * PRECISION))?;
                }
                Length(length) => {
                    solver.add_constraint(size | EQ(LENGTH_SIZE_EQ) | (length * PRECISION))?;
                }
                Percentage(percentage) => {
                    let gaps = self.spacing * (count - 1) as f64 * PRECISION;
                    let share = (area_size.clone() - gaps) * percentage / 100.0;
                    solver.add_constraint(size | EQ(PERCENTAGE_SIZE_EQ) | share)?;
                }
                Fill(_) => solver.add_constraint(size | EQ(FILL_GROW) | area_size.clone())?,
            }
        }
        let growing: Vec<(Span, f64)> = segments
            .iter()
            .zip(&self.segments)
            .filter_map(|(segment, constraint)| match constraint {
                Fill(scale) => Some((*segment, *scale)),
                Min(_) => Some((*segment, 1.0)),
                _ => None,
            })
            .collect();
        for ((left, left_scale), (right, right_scale)) in pairs(&growing) {
            let left = right_scale * size(left);
            solver.add_constraint(left | EQ(GROW) | (left_scale * size(right)))?;
        }
        for neighbors in segments.windows(2) {
            solver.add_constraint(size(neighbors[0]) | EQ(Strength::WEAK) | size(neighbors[1]))?;
        }

        let sizes = segments
            .iter()
            .map(|(start, end)| (solver.get_value(*end) - solver.get_value(*start)) / PRECISION);
        Ok(sizes.collect())
    }
}

/// The segments share the space left by the gaps equally.
#[rstest]
#[case::space_evenly(Layout { segments: vec![Min(11.0); 32], spacing: 1.0, x: 0.0, width: 300.0, outer_gaps: true }, 267.0 / 32.0)]
#[case::space_between(Layout { segments: vec![Min(1.0); 29], spacing: 2.0, x: 7.0, width: 29.0, outer_gaps: false }, 0.0)]
#[timeout(Duration::from_secs(60))]
fn segments_are_equal(#[case] layout: Layout, #[case] expected: f64) {
    let expected = vec![expected; layout.segments.len()];
    assert_sizes(&layout.solve().unwrap(), &expected);
}

/// Every segment gets the size it asks for, and the fills share the rest in proportion.
///
/// Rows that should tie differ by a rounding error here. Unless the solver allows for that, it
/// gives several segments the full width.
#[test]
fn mixed_segments_get_their_sizes() {
    let mut segments = vec![Length(9.0); 27];
    segments[1] = Fill(7.0);
    segments[2] = Max(7.0);
    segments[3] = Fill(11.0);
    segments[10] = Fill(9.0);
    segments[16] = Percentage(9.0);
    segments[24] = Fill(4.0);
    let layout = Layout {
        segments,
        spacing: 0.0,
        x: 7.0,
        width: 301.0,
        outer_gaps: true,
    };

    let percentage = 301.0 * 0.09;
    let fill_unit = (301.0 - 21.0 * 9.0 - 7.0 - percentage) / 31.0;
    let mut expected = vec![9.0; 27];
    expected[1] = 7.0 * fill_unit;
    expected[2] = 7.0;
    expected[3] = 11.0 * fill_unit;
    expected[10] = 9.0 * fill_unit;
    expected[16] = percentage;
    expected[24] = 4.0 * fill_unit;
    assert_sizes(&layout.solve().unwrap(), &expected);
}

fn assert_sizes(sizes: &[f64], expected: &[f64]) {
    for (size, expected_size) in sizes.iter().zip(expected) {
        assert!(
            (size - expected_size).abs() < 0.01,
            "expected {expected:?}\n     got {sizes:?}"
        );
    }
}
