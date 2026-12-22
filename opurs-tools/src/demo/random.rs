//! glibc's `rand()`, the random source of upstream's `opus_demo` on Linux.

/// The largest value [`Random::next`] returns, glibc's `RAND_MAX`.
pub(super) const RAND_MAX: i32 = i32::MAX;

const DEGREE: usize = 31;
const SEPARATION: usize = 3;

/// The additive feedback generator behind glibc's `rand()` and `random()`.
pub(super) struct Random {
    state: [u32; DEGREE],
    front: usize,
    rear: usize,
}

impl Random {
    /// Returns the generator `srand(seed)` leaves.
    pub(super) fn new(seed: u32) -> Self {
        let mut state = [0u32; DEGREE];
        let mut word = seed.max(1) as i32;
        state[0] = word as u32;
        for slot in state.iter_mut().skip(1) {
            let hi = word / 127_773;
            let lo = word % 127_773;
            word = 16_807 * lo - 2_836 * hi;
            if word < 0 {
                word += i32::MAX;
            }
            *slot = word as u32;
        }
        let mut random = Self {
            state,
            front: SEPARATION,
            rear: 0,
        };
        for _ in 0..10 * DEGREE {
            random.next();
        }
        random
    }

    /// Returns the next value in `0..=RAND_MAX`, as `rand()` does.
    pub(super) fn next(&mut self) -> i32 {
        let value = self.state[self.front].wrapping_add(self.state[self.rear]);
        self.state[self.front] = value;
        self.front = (self.front + 1) % DEGREE;
        self.rear = (self.rear + 1) % DEGREE;
        (value >> 1) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::Random;

    #[test]
    fn seed_one_matches_glibc_rand() {
        let mut random = Random::new(1);
        let values: Vec<i32> = (0..5).map(|_| random.next()).collect();
        assert_eq!(
            values,
            [1804289383, 846930886, 1681692777, 1714636915, 1957747793]
        );
    }

    #[test]
    fn seed_zero_is_seed_one() {
        let mut zero = Random::new(0);
        let mut one = Random::new(1);
        for _ in 0..100 {
            assert_eq!(zero.next(), one.next());
        }
    }
}
