use serde::{Deserialize, Serialize};

/// Strategy for initializing the initial population coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Initializer {
    /// Improved Distributed Latin Hypercube sampling with Beachkofski-Grandhi distance-optimal strata selection.
    LatinHypercube {
        /// Number of duplicate candidate choices evaluated per stratum selection (default: 2).
        duplication: usize,
    },
    /// Deterministic low-discrepancy Halton quasi-random sequence.
    Halton,
    /// Uniform pseudo-random distribution across bounds.
    Uniform,
}

impl Default for Initializer {
    fn default() -> Self {
        Initializer::LatinHypercube { duplication: 2 }
    }
}

/// Crossover operator for discrete (`i64`) variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CxInt {
    /// Multi-point crossover with `n_cuts` split points.
    MultiPoint {
        /// Number of cut points (default: 1).
        n_cuts: usize,
    },
    /// Davis's Order Crossover (OX1) preserving relative order of integer alleles (permutations).
    OrderOx1,
}

impl Default for CxInt {
    fn default() -> Self {
        CxInt::MultiPoint { n_cuts: 1 }
    }
}

/// Mutation operator for discrete (`i64`) variables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MtInt {
    /// Random single-step increment or decrement within bounds.
    #[default]
    Step,
    /// Bit-flip mutation (`0 <-> 1`) for binary topology masks.
    Binary,
    /// Displacement mutation (DM) shifting a random subsequence to a new position.
    DisplacementDm,
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_enums_defaults_and_traits() {
        let init = Initializer::default();
        assert_eq!(init, Initializer::LatinHypercube { duplication: 2 });
        assert_eq!(init.clone(), init);

        let cx = CxInt::default();
        assert_eq!(cx, CxInt::MultiPoint { n_cuts: 1 });
        assert_eq!(cx.clone(), cx);

        let mt = MtInt::default();
        assert_eq!(mt, MtInt::Step);
        assert_eq!(mt.clone(), mt);

        // Debug prints
        assert!(!format!("{:?}", init).is_empty());
        assert!(!format!("{:?}", cx).is_empty());
        assert!(!format!("{:?}", mt).is_empty());
    }

    #[test]
    fn test_enums_serde() {
        let init = Initializer::Halton;
        let serialized = serde_json::to_string(&init).unwrap();
        let deserialized: Initializer = serde_json::from_str(&serialized).unwrap();
        assert_eq!(init, deserialized);

        let cx = CxInt::OrderOx1;
        let serialized = serde_json::to_string(&cx).unwrap();
        let deserialized: CxInt = serde_json::from_str(&serialized).unwrap();
        assert_eq!(cx, deserialized);

        let mt = MtInt::Binary;
        let serialized = serde_json::to_string(&mt).unwrap();
        let deserialized: MtInt = serde_json::from_str(&serialized).unwrap();
        assert_eq!(mt, deserialized);

        let mt_dm = MtInt::DisplacementDm;
        let serialized = serde_json::to_string(&mt_dm).unwrap();
        let deserialized: MtInt = serde_json::from_str(&serialized).unwrap();
        assert_eq!(mt_dm, deserialized);

        let init_uni = Initializer::Uniform;
        let serialized = serde_json::to_string(&init_uni).unwrap();
        let deserialized: Initializer = serde_json::from_str(&serialized).unwrap();
        assert_eq!(init_uni, deserialized);
    }
}
