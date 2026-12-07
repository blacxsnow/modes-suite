use std::fmt;

/// SI dimension exponents: length, time, mass, current, temperature, amount,
/// luminous intensity. Angles are dimensionless.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dimension {
    pub length: i8,
    pub time: i8,
    pub mass: i8,
    pub current: i8,
    pub temperature: i8,
    pub amount: i8,
    pub luminous: i8,
}

impl Dimension {
    pub const NONE: Self = Self::new(0, 0, 0, 0, 0, 0, 0);
    pub const LENGTH: Self = Self::new(1, 0, 0, 0, 0, 0, 0);
    pub const TIME: Self = Self::new(0, 1, 0, 0, 0, 0, 0);
    pub const MASS: Self = Self::new(0, 0, 1, 0, 0, 0, 0);
    pub const CURRENT: Self = Self::new(0, 0, 0, 1, 0, 0, 0);
    pub const TEMPERATURE: Self = Self::new(0, 0, 0, 0, 1, 0, 0);
    pub const VELOCITY: Self = Self::new(1, -1, 0, 0, 0, 0, 0);
    pub const ACCELERATION: Self = Self::new(1, -2, 0, 0, 0, 0, 0);
    pub const FORCE: Self = Self::new(1, -2, 1, 0, 0, 0, 0);
    pub const ENERGY: Self = Self::new(2, -2, 1, 0, 0, 0, 0);
    pub const POWER: Self = Self::new(2, -3, 1, 0, 0, 0, 0);
    pub const FREQUENCY: Self = Self::new(0, -1, 0, 0, 0, 0, 0);
    pub const CHARGE: Self = Self::new(0, 1, 0, 1, 0, 0, 0);
    pub const VOLTAGE: Self = Self::new(2, -3, 1, -1, 0, 0, 0);

    pub const fn new(
        length: i8,
        time: i8,
        mass: i8,
        current: i8,
        temperature: i8,
        amount: i8,
        luminous: i8,
    ) -> Self {
        Self {
            length,
            time,
            mass,
            current,
            temperature,
            amount,
            luminous,
        }
    }

    pub fn mul(self, other: Self) -> Self {
        Self::new(
            self.length + other.length,
            self.time + other.time,
            self.mass + other.mass,
            self.current + other.current,
            self.temperature + other.temperature,
            self.amount + other.amount,
            self.luminous + other.luminous,
        )
    }

    pub fn div(self, other: Self) -> Self {
        self.mul(other.inverse())
    }

    pub fn pow(self, n: i8) -> Self {
        Self::new(
            self.length * n,
            self.time * n,
            self.mass * n,
            self.current * n,
            self.temperature * n,
            self.amount * n,
            self.luminous * n,
        )
    }

    pub fn inverse(self) -> Self {
        self.pow(-1)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub symbol: &'static str,
    pub dimension: Dimension,
    pub scale: f64,
}

impl Unit {
    pub const fn new(symbol: &'static str, dimension: Dimension, scale: f64) -> Self {
        Self {
            symbol,
            dimension,
            scale,
        }
    }
}

pub const METRE: Unit = Unit::new("m", Dimension::LENGTH, 1.0);
pub const SECOND: Unit = Unit::new("s", Dimension::TIME, 1.0);
pub const KILOGRAM: Unit = Unit::new("kg", Dimension::MASS, 1.0);
pub const NEWTON: Unit = Unit::new("N", Dimension::FORCE, 1.0);
pub const JOULE: Unit = Unit::new("J", Dimension::ENERGY, 1.0);
pub const HERTZ: Unit = Unit::new("Hz", Dimension::FREQUENCY, 1.0);
pub const COULOMB: Unit = Unit::new("C", Dimension::CHARGE, 1.0);
pub const VOLT: Unit = Unit::new("V", Dimension::VOLTAGE, 1.0);
pub const RADIAN: Unit = Unit::new("rad", Dimension::NONE, 1.0);

/// A value with an explicit unit.
#[derive(Clone, Copy, Debug)]
pub struct Quantity {
    pub value: f64,
    pub unit: Unit,
}

impl Quantity {
    pub const fn new(value: f64, unit: Unit) -> Self {
        Self { value, unit }
    }

    pub fn to(self, unit: Unit) -> Option<Self> {
        if self.unit.dimension != unit.dimension {
            return None;
        }
        Some(Self::new(
            self.value * self.unit.scale / unit.scale,
            unit,
        ))
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.value, self.unit.symbol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn force_units_are_consistent() {
        let mass = Quantity::new(2.0, KILOGRAM);
        let accel = Quantity::new(3.0, Unit::new("m/s²", Dimension::ACCELERATION, 1.0));
        assert_eq!(mass.unit.dimension.mul(accel.unit.dimension), Dimension::FORCE);
        assert_eq!(mass.value * accel.value, 6.0);
    }

    #[test]
    fn rejects_incompatible_conversion() {
        let q = Quantity::new(1.0, METRE);
        assert!(q.to(SECOND).is_none());
    }
}
