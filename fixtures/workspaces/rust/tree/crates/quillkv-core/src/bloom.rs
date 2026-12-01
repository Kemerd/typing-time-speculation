//! Bloom filter used to skip tables that cannot contain a key.
//!
//! One filter covers the user keys of a whole table. It is built with double
//! hashing: a single 64-bit hash yields a start position and an odd stride,
//! and each probe steps by that stride.
//!
//! Encoded form: the bit array followed by one byte holding the probe count.

/// Largest probe count a filter may claim; higher values are reserved.
const MAX_PROBES: usize = 30;

/// Smallest bit array ever built, so tiny tables still get a usable filter.
const MIN_BITS: usize = 64;

/// 64-bit FNV-1a followed by a final avalanche step.
pub fn hash_key(key: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // Mix the high bits down so short keys spread across the whole array.
    h ^= h >> 32;
    h = h.wrapping_mul(0xd6e8_feb8_6659_fd93);
    h ^ (h >> 32)
}

/// Optimal probe count for a given budget: bits_per_key * ln(2), clamped.
pub fn probe_count(bits_per_key: usize) -> usize {
    let k = (bits_per_key as f64 * 0.69) as usize;
    k.clamp(1, MAX_PROBES)
}

/// Collects key hashes while a table is being written.
#[derive(Default)]
pub struct BloomBuilder {
    hashes: Vec<u64>,
}

impl BloomBuilder {
    /// An empty builder.
    pub fn new() -> BloomBuilder {
        BloomBuilder::default()
    }

    /// Registers one user key.
    pub fn add(&mut self, user_key: &[u8]) {
        self.hashes.push(hash_key(user_key));
    }

    /// Number of keys registered so far.
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    /// True when no key was registered.
    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    /// Produces the encoded filter for the registered keys.
    pub fn finish(&self, bits_per_key: usize) -> Vec<u8> {
        let wanted = (self.hashes.len() * bits_per_key).max(MIN_BITS);
        let nbytes = (wanted + 7) / 8;
        let nbits = nbytes * 8;
        let k = probe_count(bits_per_key);

        let mut bits = vec![0u8; nbytes];
        for &h in &self.hashes {
            let mut pos = h;
            let stride = (h >> 33) | 1;
            for _ in 0..k {
                let bit = (pos % nbits as u64) as usize;
                bits[bit / 8] |= 1 << (bit % 8);
                pos = pos.wrapping_add(stride);
            }
        }
        bits.push(k as u8);
        bits
    }
}

/// A decoded filter ready to answer membership queries.
#[derive(Clone, Debug)]
pub struct BloomFilter {
    bits: Vec<u8>,
    k: usize,
}

impl BloomFilter {
    /// Parses an encoded filter; `None` when the bytes are too short to hold one.
    pub fn from_bytes(encoded: &[u8]) -> Option<BloomFilter> {
        let (&k, bits) = encoded.split_last()?;
        if bits.is_empty() {
            return None;
        }
        Some(BloomFilter { bits: bits.to_vec(), k: k as usize })
    }

    /// False means the key is definitely absent; true means it may be present.
    pub fn may_contain(&self, user_key: &[u8]) -> bool {
        // A probe count above the maximum is reserved for future encodings, so
        // treat such filters as "cannot rule anything out".
        if self.k == 0 || self.k > MAX_PROBES {
            return true;
        }
        let nbits = (self.bits.len() * 8) as u64;
        let h = hash_key(user_key);
        let stride = (h >> 33) | 1;
        let mut pos = h;
        for _ in 0..self.k {
            let bit = (pos % nbits) as usize;
            if self.bits[bit / 8] & (1 << (bit % 8)) == 0 {
                return false;
            }
            pos = pos.wrapping_add(stride);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(n: usize, bits_per_key: usize) -> BloomFilter {
        let mut b = BloomBuilder::new();
        for i in 0..n {
            b.add(format!("key-{:08}", i).as_bytes());
        }
        BloomFilter::from_bytes(&b.finish(bits_per_key)).unwrap()
    }

    #[test]
    fn no_false_negatives() {
        let f = build(5_000, 10);
        for i in 0..5_000 {
            assert!(f.may_contain(format!("key-{:08}", i).as_bytes()));
        }
    }

    #[test]
    fn false_positive_rate_stays_low() {
        let f = build(10_000, 10);
        let hits = (0..10_000)
            .filter(|i| f.may_contain(format!("other-{:08}", i).as_bytes()))
            .count();
        // Ten bits per key should land near 1%; leave generous headroom.
        assert!(hits < 300, "too many false positives: {}", hits);
    }

    #[test]
    fn probe_count_follows_the_budget() {
        assert_eq!(probe_count(10), 6);
        assert_eq!(probe_count(1), 1);
        assert_eq!(probe_count(64), MAX_PROBES);
    }

    #[test]
    fn empty_input_does_not_decode() {
        assert!(BloomFilter::from_bytes(&[]).is_none());
        assert!(BloomFilter::from_bytes(&[6]).is_none());
    }
}
