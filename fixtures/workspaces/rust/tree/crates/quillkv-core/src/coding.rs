//! Varint and fixed-width integer coding helpers.
//!
//! All multi-byte fixed integers are little endian. Varints use the usual
//! 7-bits-per-byte continuation scheme. Every reader returns `None` on short
//! or malformed input instead of panicking.

/// Appends `v` as a base-128 varint.
pub fn put_varint64(dst: &mut Vec<u8>, mut v: u64) {
    // Emit 7 bits at a time, setting the high bit while more bytes follow.
    while v >= 0x80 {
        dst.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    dst.push(v as u8);
}

/// Decodes a varint, returning the value and the number of bytes consumed.
pub fn get_varint64(src: &[u8]) -> Option<(u64, usize)> {
    let mut result: u64 = 0;
    let mut shift = 0u32;
    for (i, &b) in src.iter().enumerate() {
        // A u64 never needs more than 10 bytes; refuse anything longer.
        if shift > 63 {
            return None;
        }
        result |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some((result, i + 1));
        }
        shift += 7;
    }
    None
}

/// Appends a little-endian u32.
pub fn put_fixed32(dst: &mut Vec<u8>, v: u32) {
    dst.extend_from_slice(&v.to_le_bytes());
}

/// Reads a little-endian u32 from the front of `src`.
pub fn get_fixed32(src: &[u8]) -> Option<u32> {
    let bytes: [u8; 4] = src.get(..4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

/// Appends a little-endian u64.
pub fn put_fixed64(dst: &mut Vec<u8>, v: u64) {
    dst.extend_from_slice(&v.to_le_bytes());
}

/// Reads a little-endian u64 from the front of `src`.
pub fn get_fixed64(src: &[u8]) -> Option<u64> {
    let bytes: [u8; 8] = src.get(..8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// Appends `data` preceded by its length as a varint.
pub fn put_length_prefixed(dst: &mut Vec<u8>, data: &[u8]) {
    put_varint64(dst, data.len() as u64);
    dst.extend_from_slice(data);
}

/// Reads a length-prefixed slice, returning it and the total bytes consumed.
pub fn get_length_prefixed(src: &[u8]) -> Option<(&[u8], usize)> {
    let (len, used) = get_varint64(src)?;
    let len = usize::try_from(len).ok()?;
    let end = used.checked_add(len)?;
    let body = src.get(used..end)?;
    Some((body, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_round_trips_edge_values() {
        for &v in &[0u64, 1, 127, 128, 300, 16_383, 16_384, u32::MAX as u64, u64::MAX] {
            let mut buf = Vec::new();
            put_varint64(&mut buf, v);
            assert_eq!(get_varint64(&buf), Some((v, buf.len())));
        }
    }

    #[test]
    fn truncated_varint_is_rejected() {
        assert_eq!(get_varint64(&[0x80, 0x80]), None);
        assert_eq!(get_varint64(&[]), None);
    }

    #[test]
    fn fixed_width_round_trips() {
        let mut buf = Vec::new();
        put_fixed32(&mut buf, 0xdead_beef);
        put_fixed64(&mut buf, 0x0123_4567_89ab_cdef);
        assert_eq!(get_fixed32(&buf), Some(0xdead_beef));
        assert_eq!(get_fixed64(&buf[4..]), Some(0x0123_4567_89ab_cdef));
        assert_eq!(get_fixed32(&buf[..3]), None);
    }

    #[test]
    fn length_prefixed_checks_bounds() {
        let mut buf = Vec::new();
        put_length_prefixed(&mut buf, b"quill");
        assert_eq!(get_length_prefixed(&buf), Some((&b"quill"[..], 6)));
        // Claim 9 bytes but supply only 2.
        assert_eq!(get_length_prefixed(&[9, 1, 2]), None);
    }
}
