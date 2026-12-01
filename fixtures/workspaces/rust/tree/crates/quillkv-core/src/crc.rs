//! CRC-32 (IEEE polynomial) used to frame WAL records and table blocks.
//!
//! Stored checksums are "masked" so that a CRC of data that itself embeds a CRC
//! does not collapse into a trivially predictable value.

/// Reflected IEEE polynomial.
const POLY: u32 = 0xedb8_8320;

/// Constant added while masking, taken from the common rotate-and-add scheme.
const MASK_DELTA: u32 = 0xa282_ead8;

/// Lookup table built at compile time.
const TABLE: [u32; 256] = build_table();

/// Builds the byte-wise lookup table in a const context.
const fn build_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

/// CRC of a single buffer.
pub fn crc32(data: &[u8]) -> u32 {
    crc32_extend(0, data)
}

/// Continues a running CRC with more bytes, so `crc32(a ++ b)` can be computed
/// as `crc32_extend(crc32(a), b)` without concatenating.
pub fn crc32_extend(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c = TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// Rotates and offsets a CRC before it is written to disk.
pub fn mask(crc: u32) -> u32 {
    ((crc >> 15) | (crc << 17)).wrapping_add(MASK_DELTA)
}

/// Inverse of [`mask`].
pub fn unmask(masked: u32) -> u32 {
    let rot = masked.wrapping_sub(MASK_DELTA);
    (rot >> 17) | (rot << 15)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_standard_check_value() {
        // The canonical CRC-32 check string.
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn extend_equals_one_shot() {
        let whole = crc32(b"hello world");
        let split = crc32_extend(crc32(b"hello "), b"world");
        assert_eq!(whole, split);
    }

    #[test]
    fn mask_round_trips() {
        for &c in &[0u32, 1, 0xffff_ffff, 0xcbf4_3926] {
            assert_eq!(unmask(mask(c)), c);
        }
    }
}
