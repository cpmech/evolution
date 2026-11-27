#![warn(missing_docs)]

//! # evolution
//!
//! Differential evolution and hybrid genetic algorithms for constrained single- and multi-objective optimization.
//!
//! Built on `russell_lab` and `russell_stat`, `evolution` implements the parameter-free Out-of-Range (OOR)
//! hierarchical dominance framework, product-form crowding distance, and island-based parallel execution.

/// Configuration parameters for the evolutionary algorithm solver.
pub mod config;
/// Core enumerations for initializers, crossover, and mutation operators.
pub mod enums;
/// Population sampling generators including Latin Hypercube and Halton sequences.
pub mod generators;
/// Individual solution representation and Pareto dominance relations.
pub mod individual;
/// Workspace for non-dominated sorting, product crowding distance, and IGD metrics.
pub mod metrics;
/// Continuous and discrete evolutionary reproduction and mutation operators.
pub mod operators;
/// Problem definition for objective functions, constraints, and variable bounds.
pub mod problem;
/// Internal pseudo-random number generation and shuffling utilities.
pub(crate) mod rng;

pub use config::*;
pub use enums::*;
pub use generators::*;
pub use individual::*;
pub use metrics::*;
pub use operators::*;
pub use problem::*;

/// Error message represented as a static string slice.
pub type StrError = &'static str;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctest;
