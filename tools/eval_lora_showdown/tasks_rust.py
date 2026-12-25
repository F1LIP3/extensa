"""Rust showdown tasks (10): library crates (src/lib.rs plus modules) graded by a hidden integration test."""

from __future__ import annotations

from common import d, rust_task


def _t(family: str, category: str, crate: str, spec: str, workspace: dict, reference: dict, files: list[str],
       hidden: str, smoke: str) -> dict:
    h, v = rust_task(files, hidden, crate)
    cmd = (f"rustc --crate-type lib --crate-name {crate} --edition 2021 -C overflow-checks=on -o /tmp/rs-lib{crate}.rlib src/lib.rs"
           f" && rustc --test --edition 2021 -L /tmp --extern {crate}=/tmp/rs-lib{crate}.rlib -o /tmp/rs-smoke tests/smoke.rs"
           " && /tmp/rs-smoke")
    spec = d(spec).rstrip() + (f"\n\nRust 2021 edition with std only (no Cargo, no external crates). Self-test: `{cmd}`. "
                               "Hidden tests link against your crate as an external library, with overflow checks on.\n")
    ws = {**workspace, "tests/smoke.rs": f"use {crate}::*;\n\n" + d(smoke)}
    return {"family": family, "category": category, "spec": spec, "workspace": ws, "reference": reference,
            "hidden": h, "verify": v}


TASKS: list[dict] = []

# ------------------------------------------------------------------------------------------------ 0 bit io
_BIT_BUG = d('''
    //! MSB-first bit writer and reader.

    #[derive(Debug, PartialEq, Eq)]
    pub enum BitError {
        Eof,
        TooWide,
    }

    #[derive(Default)]
    pub struct BitWriter {
        bytes: Vec<u8>,
        bits_in_last: u32,
    }

    impl BitWriter {
        pub fn new() -> Self {
            Self::default()
        }

        /// Append the low `n` bits of `value`, most significant first.
        pub fn write_bits(&mut self, value: u64, n: u32) -> Result<(), BitError> {
            for i in (0..n).rev() {
                let bit = ((value >> i) & 1) as u8;
                if self.bits_in_last == 0 {
                    self.bytes.push(0);
                }
                let last = self.bytes.len() - 1;
                self.bytes[last] |= bit << (7 - self.bits_in_last);
                self.bits_in_last = (self.bits_in_last + 1) % 8;
            }
            Ok(())
        }

        pub fn bit_len(&self) -> usize {
            self.bytes.len() * 8 + self.bits_in_last as usize
        }

        pub fn into_bytes(self) -> Vec<u8> {
            self.bytes
        }
    }

    pub struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> BitReader<'a> {
        pub fn new(data: &'a [u8]) -> Self {
            BitReader { data, pos: 0 }
        }

        pub fn read_bits(&mut self, n: u32) -> Result<u64, BitError> {
            let mut v = 0u64;
            for _ in 0..n {
                let byte = self.data[self.pos / 8];
                let bit = (byte >> (7 - self.pos % 8)) & 1;
                v = (v << 1) | bit as u64;
                self.pos += 1;
            }
            Ok(v)
        }

        pub fn position(&self) -> usize {
            self.pos
        }
    }
''')
_BIT_FIX = d('''
    //! MSB-first bit writer and reader.

    #[derive(Debug, PartialEq, Eq)]
    pub enum BitError {
        Eof,
        TooWide,
    }

    #[derive(Default)]
    pub struct BitWriter {
        bytes: Vec<u8>,
        bits_in_last: u32,
    }

    impl BitWriter {
        pub fn new() -> Self {
            Self::default()
        }

        /// Append the low `n` bits of `value`, most significant first.
        pub fn write_bits(&mut self, value: u64, n: u32) -> Result<(), BitError> {
            if n > 64 || (n < 64 && value >> n != 0) {
                return Err(BitError::TooWide);
            }
            for i in (0..n).rev() {
                let bit = ((value >> i) & 1) as u8;
                if self.bits_in_last == 0 {
                    self.bytes.push(0);
                }
                let last = self.bytes.len() - 1;
                self.bytes[last] |= bit << (7 - self.bits_in_last);
                self.bits_in_last = (self.bits_in_last + 1) % 8;
            }
            Ok(())
        }

        /// Pad with zero bits up to the next byte boundary.
        pub fn align(&mut self) {
            self.bits_in_last = 0;
        }

        pub fn bit_len(&self) -> usize {
            if self.bits_in_last == 0 {
                self.bytes.len() * 8
            } else {
                (self.bytes.len() - 1) * 8 + self.bits_in_last as usize
            }
        }

        pub fn into_bytes(self) -> Vec<u8> {
            self.bytes
        }
    }

    pub struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> BitReader<'a> {
        pub fn new(data: &'a [u8]) -> Self {
            BitReader { data, pos: 0 }
        }

        pub fn read_bits(&mut self, n: u32) -> Result<u64, BitError> {
            if n > 64 {
                return Err(BitError::TooWide);
            }
            if self.pos + n as usize > self.data.len() * 8 {
                return Err(BitError::Eof);
            }
            let mut v = 0u64;
            for _ in 0..n {
                let byte = self.data[self.pos / 8];
                let bit = (byte >> (7 - self.pos % 8)) & 1;
                v = (v << 1) | bit as u64;
                self.pos += 1;
            }
            Ok(v)
        }

        /// Skip to the next byte boundary (no-op if already aligned).
        pub fn align(&mut self) {
            self.pos = (self.pos + 7) / 8 * 8;
            if self.pos > self.data.len() * 8 {
                self.pos = self.data.len() * 8;
            }
        }

        pub fn position(&self) -> usize {
            self.pos
        }

        pub fn remaining(&self) -> usize {
            self.data.len() * 8 - self.pos
        }
    }
''')
TASKS.append(_t("bit-stream", "multi-bug-extend", "bitio", '''
    # bitio: fix the bit writer/reader

    `src/lib.rs` provides an MSB-first `BitWriter` and `BitReader` used by a compression format. Required:

    - `write_bits(value, n)`: `n` may be 0..=64. If `n > 64`, or `value` has a set bit at position `n` or above,
      return `Err(BitError::TooWide)` and write nothing.
    - `bit_len()` is the exact number of bits written so far (it is wrong today for partial bytes).
    - New: `BitWriter::align()` pads with zero bits to the next byte boundary (no-op when aligned).
    - `read_bits(n)` returns the next `n` bits (0..=64) as an integer; `n > 64` is `Err(TooWide)`. Reading past
      the end returns `Err(BitError::Eof)` without consuming anything (today it panics).
    - New: `BitReader::align()` skips to the next byte boundary (never past the end) and
      `BitReader::remaining()` returns the number of unread bits.
''', {"src/lib.rs": _BIT_BUG}, {"src/lib.rs": _BIT_FIX}, ["src/lib.rs"], '''
    #[test]
    fn widths_and_errors() {
        let mut w = BitWriter::new();
        assert_eq!(w.write_bits(0b101, 3), Ok(()));
        assert_eq!(w.bit_len(), 3);
        assert_eq!(w.write_bits(0b1000, 3), Err(BitError::TooWide));
        assert_eq!(w.write_bits(1, 65), Err(BitError::TooWide));
        assert_eq!(w.bit_len(), 3);
        assert_eq!(w.write_bits(u64::MAX, 64), Ok(()));
        assert_eq!(w.bit_len(), 67);
        assert_eq!(w.write_bits(0, 0), Ok(()));
        w.align();
        assert_eq!(w.bit_len(), 72);
        w.align();
        assert_eq!(w.bit_len(), 72);
        assert_eq!(w.write_bits(1, 1), Ok(()));
        assert_eq!(w.bit_len(), 73);
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), 10);
        assert_eq!(bytes[0], 0b1011_1111);
        assert_eq!(bytes[8], 0b1110_0000);
        assert_eq!(bytes[9], 0b1000_0000);
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits(3), Ok(5));
        assert_eq!(r.read_bits(64), Ok(u64::MAX));
        assert_eq!(r.position(), 67);
        r.align();
        assert_eq!(r.position(), 72);
        assert_eq!(r.remaining(), 8);
        assert_eq!(r.read_bits(65), Err(BitError::TooWide));
        assert_eq!(r.read_bits(9), Err(BitError::Eof));
        assert_eq!(r.position(), 72);
        assert_eq!(r.read_bits(1), Ok(1));
        assert_eq!(r.read_bits(7), Ok(0));
        assert_eq!(r.read_bits(1), Err(BitError::Eof));
        assert_eq!(r.read_bits(0), Ok(0));
        r.align();
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn empty_and_roundtrip() {
        let w = BitWriter::new();
        assert_eq!(w.bit_len(), 0);
        assert!(w.into_bytes().is_empty());
        let mut r = BitReader::new(&[]);
        assert_eq!(r.read_bits(1), Err(BitError::Eof));
        r.align();
        assert_eq!(r.position(), 0);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut items = Vec::new();
        let mut w = BitWriter::new();
        let mut total = 0usize;
        for i in 0..3000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let n = (seed % 65) as u32;
            let v = if n == 64 { seed } else { seed & ((1u64 << n) - 1) };
            assert_eq!(w.write_bits(v, n), Ok(()));
            total += n as usize;
            if i % 97 == 0 {
                w.align();
                total = (total + 7) / 8 * 8;
                items.push((v, n, true));
            } else {
                items.push((v, n, false));
            }
            assert_eq!(w.bit_len(), total);
        }
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for (v, n, aligned) in items {
            assert_eq!(r.read_bits(n), Ok(v));
            if aligned {
                r.align();
            }
        }
        assert!(r.remaining() < 8);
    }
''', '''
    #[test]
    fn smoke() {
        let mut w = BitWriter::new();
        w.write_bits(0b1011, 4).unwrap();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits(4), Ok(0b1011));
    }
'''))

# ------------------------------------------------------------------------------------------------ 1 leb128
_LEB_STUB = d('''
    //! LEB128 variable-length integers (as used by WebAssembly and DWARF).

    #[derive(Debug, PartialEq, Eq)]
    pub enum LebError {
        Truncated,
        Overflow,
    }

    pub fn encode_u64(_v: u64, _out: &mut Vec<u8>) {
        unimplemented!()
    }

    pub fn decode_u64(_data: &[u8]) -> Result<(u64, usize), LebError> {
        unimplemented!()
    }

    pub fn encode_i64(_v: i64, _out: &mut Vec<u8>) {
        unimplemented!()
    }

    pub fn decode_i64(_data: &[u8]) -> Result<(i64, usize), LebError> {
        unimplemented!()
    }
''')
_LEB_FIX = d('''
    //! LEB128 variable-length integers (as used by WebAssembly and DWARF).

    #[derive(Debug, PartialEq, Eq)]
    pub enum LebError {
        Truncated,
        Overflow,
    }

    pub fn encode_u64(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    pub fn decode_u64(data: &[u8]) -> Result<(u64, usize), LebError> {
        let mut result = 0u64;
        for (i, &b) in data.iter().enumerate() {
            let shift = 7 * i as u32;
            if i == 9 {
                // Only the lowest bit of the 10th byte fits; it must also be the last byte.
                if b & 0x7e != 0 || b & 0x80 != 0 {
                    return Err(LebError::Overflow);
                }
            }
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok((result, i + 1));
            }
        }
        Err(LebError::Truncated)
    }

    pub fn encode_i64(mut v: i64, out: &mut Vec<u8>) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            let done = (v == 0 && byte & 0x40 == 0) || (v == -1 && byte & 0x40 != 0);
            if done {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    pub fn decode_i64(data: &[u8]) -> Result<(i64, usize), LebError> {
        let mut result = 0i64;
        for (i, &b) in data.iter().enumerate() {
            let shift = 7 * i as u32;
            if i == 9 {
                // 63 bits are already filled: bit 0 is bit 63 and bits 1..6 must repeat it (0x00 or 0x7f).
                if b != 0x00 && b != 0x7f {
                    return Err(LebError::Overflow);
                }
                if b == 0x7f {
                    result |= i64::MIN;
                }
                return Ok((result, i + 1));
            }
            result |= ((b & 0x7f) as i64) << shift;
            if b & 0x80 == 0 {
                let used = shift + 7;
                if used < 64 && b & 0x40 != 0 {
                    result |= -1i64 << used;
                }
                return Ok((result, i + 1));
            }
        }
        Err(LebError::Truncated)
    }
''')
TASKS.append(_t("leb128", "implement", "leb", '''
    # leb: implement LEB128

    Implement the four functions in `src/lib.rs`:

    - `encode_u64(v, out)` appends the minimal unsigned LEB128 encoding of `v` (7 bits per byte, least significant
      group first, high bit set on every byte except the last).
    - `encode_i64(v, out)` appends the minimal signed LEB128 encoding (two's complement, sign-extended from bit 6 of
      the last byte), as defined by DWARF/WebAssembly.
    - `decode_u64(data)` / `decode_i64(data)` decode one value from the start of `data` and return
      `(value, bytes_consumed)`; bytes after the value are ignored. Non-minimal encodings (redundant `0x80` /
      `0xff` continuation groups) are accepted as long as the value fits.
    - Errors: input that ends while the continuation bit is set is `LebError::Truncated`. A value that does not fit
      in 64 bits is `LebError::Overflow`: for `u64` that is a 10th byte with any bit other than bit 0 set (or a
      continuation bit on it); for `i64`, the 10th byte must be the last and must be exactly `0x00` or `0x7f`
      (its bit 0 is bit 63 of the value and its other six bits must repeat it).
''', {"src/lib.rs": _LEB_STUB}, {"src/lib.rs": _LEB_FIX}, ["src/lib.rs"], '''
    fn eu(v: u64) -> Vec<u8> {
        let mut o = Vec::new();
        encode_u64(v, &mut o);
        o
    }
    fn ei(v: i64) -> Vec<u8> {
        let mut o = Vec::new();
        encode_i64(v, &mut o);
        o
    }

    #[test]
    fn known_vectors() {
        assert_eq!(eu(0), vec![0]);
        assert_eq!(eu(127), vec![0x7f]);
        assert_eq!(eu(128), vec![0x80, 0x01]);
        assert_eq!(eu(624485), vec![0xe5, 0x8e, 0x26]);
        assert_eq!(eu(u64::MAX), vec![0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]);
        assert_eq!(ei(0), vec![0]);
        assert_eq!(ei(-1), vec![0x7f]);
        assert_eq!(ei(63), vec![0x3f]);
        assert_eq!(ei(64), vec![0xc0, 0x00]);
        assert_eq!(ei(-64), vec![0x40]);
        assert_eq!(ei(-65), vec![0xbf, 0x7f]);
        assert_eq!(ei(-123456), vec![0xc0, 0xbb, 0x78]);
        assert_eq!(ei(i64::MIN), vec![0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f]);
        assert_eq!(ei(i64::MAX), vec![0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        let mut o = vec![9];
        encode_u64(300, &mut o);
        assert_eq!(o, vec![9, 0xac, 0x02]);
    }

    #[test]
    fn decoding_rules() {
        assert_eq!(decode_u64(&[0xe5, 0x8e, 0x26, 0xff]), Ok((624485, 3)));
        assert_eq!(decode_u64(&[0x80, 0x80, 0x00]), Ok((0, 3)));
        assert_eq!(decode_u64(&[]), Err(LebError::Truncated));
        assert_eq!(decode_u64(&[0x80]), Err(LebError::Truncated));
        assert_eq!(decode_u64(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]), Ok((u64::MAX, 10)));
        assert_eq!(decode_u64(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02]), Err(LebError::Overflow));
        assert_eq!(decode_u64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x81, 0x00]), Err(LebError::Overflow));
        assert_eq!(decode_u64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80]), Err(LebError::Overflow));
        assert_eq!(decode_i64(&[0xbf, 0x7f]), Ok((-65, 2)));
        assert_eq!(decode_i64(&[0xc0, 0x00, 0x55]), Ok((64, 2)));
        assert_eq!(decode_i64(&[0xff, 0x7f]), Ok((-1, 2)));
        assert_eq!(decode_i64(&[0x40]), Ok((-64, 1)));
        assert_eq!(decode_i64(&[0xc0]), Err(LebError::Truncated));
        assert_eq!(decode_i64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f]), Ok((i64::MIN, 10)));
        assert_eq!(decode_i64(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]), Ok((i64::MAX, 10)));
        assert_eq!(decode_i64(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]), Ok((-1, 10)));
        assert_eq!(decode_i64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00]), Ok((0, 10)));
        assert_eq!(decode_i64(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]), Err(LebError::Overflow));
        assert_eq!(decode_i64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0xc0, 0x00]), Ok((1 << 62, 10)));
        assert_eq!(decode_i64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x3f]), Err(LebError::Overflow));
        assert_eq!(decode_i64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0xff, 0x00]), Err(LebError::Overflow));
    }

    #[test]
    fn roundtrip_many() {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        for i in 0..20000u32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = s >> (i % 64);
            let e = eu(v);
            assert_eq!(decode_u64(&e), Ok((v, e.len())));
            assert_eq!(e.len(), ((64 - v.leading_zeros()).max(1) as usize + 6) / 7);
            let sv = (s as i64) >> (i % 64);
            let e = ei(sv);
            assert_eq!(decode_i64(&e), Ok((sv, e.len())));
            let bits = if sv >= 0 { 65 - sv.leading_zeros() } else { 65 - (!sv).leading_zeros() };
            assert_eq!(e.len(), (bits as usize + 6) / 7);
        }
    }
''', '''
    #[test]
    fn smoke() {
        let mut out = Vec::new();
        encode_u64(300, &mut out);
        assert_eq!(out, vec![0xac, 0x02]);
        assert_eq!(decode_u64(&out), Ok((300, 2)));
    }
'''))

# ------------------------------------------------------------------------------------------------ 2 tiny regex
_RX_STUB = d('''
    //! A small backtracking regular-expression engine (see SPEC.md).

    #[derive(Debug, PartialEq, Eq)]
    pub struct ParseError(pub String);

    pub struct Regex {
        // TODO
    }

    impl Regex {
        pub fn new(_pattern: &str) -> Result<Regex, ParseError> {
            Err(ParseError("not implemented".into()))
        }

        pub fn is_match(&self, _text: &str) -> bool {
            false
        }

        /// Leftmost match as a byte range.
        pub fn find(&self, _text: &str) -> Option<(usize, usize)> {
            None
        }
    }
''')
_RX_FIX = d('''
    //! A small backtracking regular-expression engine (see SPEC.md).

    #[derive(Debug, PartialEq, Eq)]
    pub struct ParseError(pub String);

    #[derive(Debug, Clone)]
    enum Atom {
        Char(char),
        Any,
        Class(Vec<(char, char)>, bool),
    }

    #[derive(Debug, Clone)]
    struct Piece {
        atom: Atom,
        min: usize,
        max: Option<usize>,
    }

    pub struct Regex {
        start: bool,
        end: bool,
        pieces: Vec<Piece>,
    }

    fn perl_class(c: char) -> Option<(Vec<(char, char)>, bool)> {
        let digit = vec![('0', '9')];
        let word = vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')];
        let space = vec![(' ', ' '), ('\\t', '\\t'), ('\\n', '\\n'), ('\\r', '\\r'), ('\\x0b', '\\x0c')];
        match c {
            'd' => Some((digit, false)),
            'D' => Some((digit, true)),
            'w' => Some((word, false)),
            'W' => Some((word, true)),
            's' => Some((space, false)),
            'S' => Some((space, true)),
            _ => None,
        }
    }

    fn err<T>(m: &str) -> Result<T, ParseError> {
        Err(ParseError(m.to_string()))
    }

    impl Regex {
        pub fn new(pattern: &str) -> Result<Regex, ParseError> {
            let cs: Vec<char> = pattern.chars().collect();
            let mut i = 0;
            let mut start = false;
            let mut end = false;
            let mut pieces: Vec<Piece> = Vec::new();
            if cs.first() == Some(&'^') {
                start = true;
                i = 1;
            }
            while i < cs.len() {
                let c = cs[i];
                let atom = match c {
                    '$' if i == cs.len() - 1 => {
                        end = true;
                        i += 1;
                        break;
                    }
                    '.' => Atom::Any,
                    '\\\\' => {
                        i += 1;
                        let e = *cs.get(i).ok_or(ParseError("dangling escape".into()))?;
                        match perl_class(e) {
                            Some((r, neg)) => Atom::Class(r, neg),
                            None if e.is_ascii_alphanumeric() => return err("unknown escape"),
                            None => Atom::Char(e),
                        }
                    }
                    '[' => {
                        i += 1;
                        let mut neg = false;
                        if cs.get(i) == Some(&'^') {
                            neg = true;
                            i += 1;
                        }
                        let mut ranges = Vec::new();
                        let mut first = true;
                        loop {
                            let ch = *cs.get(i).ok_or(ParseError("unclosed class".into()))?;
                            if ch == ']' && !first {
                                break;
                            }
                            first = false;
                            let lo = if ch == '\\\\' {
                                i += 1;
                                let e = *cs.get(i).ok_or(ParseError("dangling escape".into()))?;
                                if let Some((r, n)) = perl_class(e) {
                                    if n {
                                        return err("negated class inside []");
                                    }
                                    ranges.extend(r);
                                    i += 1;
                                    continue;
                                }
                                e
                            } else {
                                ch
                            };
                            if cs.get(i + 1) == Some(&'-') && cs.get(i + 2).map_or(false, |&x| x != ']') {
                                let mut hi = cs[i + 2];
                                let mut skip = 3;
                                if hi == '\\\\' {
                                    hi = *cs.get(i + 3).ok_or(ParseError("dangling escape".into()))?;
                                    skip = 4;
                                }
                                if hi < lo {
                                    return err("reversed range");
                                }
                                ranges.push((lo, hi));
                                i += skip;
                            } else {
                                ranges.push((lo, lo));
                                i += 1;
                            }
                        }
                        Atom::Class(ranges, neg)
                    }
                    '*' | '+' | '?' | '{' => return err("quantifier without operand"),
                    '^' => return err("^ only allowed at the start"),
                    '$' => return err("$ only allowed at the end"),
                    ']' | '}' => Atom::Char(c),
                    _ => Atom::Char(c),
                };
                i += 1;
                let (mut min, mut max) = (1usize, Some(1usize));
                if i < cs.len() {
                    match cs[i] {
                        '*' => { min = 0; max = None; i += 1; }
                        '+' => { min = 1; max = None; i += 1; }
                        '?' => { min = 0; max = Some(1); i += 1; }
                        '{' => {
                            let close = cs[i..].iter().position(|&x| x == '}').ok_or(ParseError("unclosed {".into()))? + i;
                            let body: String = cs[i + 1..close].iter().collect();
                            let parse = |s: &str| -> Result<usize, ParseError> {
                                if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit()) || s.len() > 4 {
                                    return err("bad repetition");
                                }
                                Ok(s.parse().unwrap())
                            };
                            if let Some((a, b)) = body.split_once(',') {
                                min = parse(a)?;
                                max = if b.is_empty() { None } else { Some(parse(b)?) };
                            } else {
                                min = parse(&body)?;
                                max = Some(min);
                            }
                            if let Some(m) = max {
                                if m < min {
                                    return err("bad repetition range");
                                }
                            }
                            i = close + 1;
                        }
                        _ => {}
                    }
                    if i < cs.len() && matches!(cs[i], '*' | '+' | '?' | '{') {
                        return err("stacked quantifiers");
                    }
                }
                pieces.push(Piece { atom, min, max });
            }
            Ok(Regex { start, end, pieces })
        }

        fn atom_matches(a: &Atom, c: char) -> bool {
            match a {
                Atom::Char(x) => *x == c,
                Atom::Any => c != '\\n',
                Atom::Class(r, neg) => r.iter().any(|&(lo, hi)| lo <= c && c <= hi) != *neg,
            }
        }

        fn match_here(&self, pi: usize, text: &[(usize, char)], ti: usize, memo: &mut Vec<Option<Option<usize>>>, width: usize) -> Option<usize> {
            let key = pi * width + ti;
            if let Some(r) = memo[key] {
                return r;
            }
            let r = if pi == self.pieces.len() {
                if !self.end || ti == text.len() { Some(ti) } else { None }
            } else {
                let p = &self.pieces[pi];
                let mut n = 0;
                while p.max.map_or(true, |m| n < m) && ti + n < text.len() && Self::atom_matches(&p.atom, text[ti + n].1) {
                    n += 1;
                }
                let mut found = None;
                if n >= p.min {
                    let mut k = n;
                    loop {
                        if let Some(e) = self.match_here(pi + 1, text, ti + k, memo, width) {
                            found = Some(e);
                            break;
                        }
                        if k == p.min {
                            break;
                        }
                        k -= 1;
                    }
                }
                found
            };
            memo[key] = Some(r);
            r
        }

        pub fn is_match(&self, text: &str) -> bool {
            self.find(text).is_some()
        }

        /// Leftmost match as a byte range.
        pub fn find(&self, text: &str) -> Option<(usize, usize)> {
            let chars: Vec<(usize, char)> = text.char_indices().collect();
            let width = chars.len() + 1;
            let mut memo = vec![None; (self.pieces.len() + 1) * width];
            let byte = |ci: usize| if ci < chars.len() { chars[ci].0 } else { text.len() };
            let last = if self.start { 0 } else { chars.len() };
            for s in 0..=last {
                if let Some(e) = self.match_here(0, &chars, s, &mut memo, width) {
                    return Some((byte(s), byte(e)));
                }
            }
            None
        }
    }
''')
TASKS.append(_t("tiny-regex", "implement", "rx", '''
    # rx: implement a small regex engine

    Implement `Regex::new`, `is_match` and `find` in `src/lib.rs`. Patterns operate on Unicode scalar values
    (`char`s); `find` returns the leftmost match as a BYTE range `(start, end)` into the text.

    Syntax:
    - Literal characters; `.` matches any char except `\\n`.
    - `[...]` classes with single chars and ranges `a-z`, negated with `[^...]`; `]` right after `[` or `[^` is
      literal; `-` first or last is literal; `\\` escapes inside classes; `\\d \\w \\s` may appear inside a class.
    - Escapes `\\d \\D \\w \\W \\s \\S` (ASCII digit / `[0-9A-Za-z_]` / ASCII whitespace ` \\t\\n\\r\\x0b\\x0c` and their
      negations); `\\` followed by any other non-alphanumeric char makes it literal; `\\` followed by another letter or
      digit is a parse error.
    - Quantifiers after an atom: `*`, `+`, `?`, `{n}`, `{n,}`, `{n,m}` (greedy, with backtracking; numbers have at
      most 4 digits and `m >= n`). A quantifier with no atom before it, or two quantifiers in a row (`a**`, `a+?`),
      is an error.
    - `^` only as the first char (anchors at the start), `$` only as the last char (anchors at the end); anywhere
      else they are errors. No groups or alternation.

    Matching semantics: the leftmost starting position wins; at that position quantifiers are greedy and the first
    successful backtracking path is returned (Perl-style, not longest). Empty matches are allowed (`find` of `a*` in
    `"bbb"` is `(0, 0)`). Errors return `Err(ParseError(..))`. Backtracking must not be exponential: tests include
    patterns such as `a*a*a*a*a*a*a*b` against 2000 `a`s.
''', {"src/lib.rs": _RX_STUB}, {"src/lib.rs": _RX_FIX}, ["src/lib.rs"], '''
    fn f(p: &str, t: &str) -> Option<(usize, usize)> {
        Regex::new(p).unwrap().find(t)
    }

    #[test]
    fn basics() {
        assert_eq!(f("abc", "xxabcxx"), Some((2, 5)));
        assert_eq!(f("a.c", "a\\nc abc"), Some((4, 7)));
        assert_eq!(f("^ab", "cab"), None);
        assert_eq!(f("^ab", "abab"), Some((0, 2)));
        assert_eq!(f("ab$", "abab"), Some((2, 4)));
        assert_eq!(f("^$", ""), Some((0, 0)));
        assert_eq!(f("a*", "bbb"), Some((0, 0)));
        assert_eq!(f("a+", "bbaaab"), Some((2, 5)));
        assert_eq!(f("colou?r", "my color"), Some((3, 8)));
        assert_eq!(f("a{2,3}", "aaaa"), Some((0, 3)));
        assert_eq!(f("a{2}", "a aa"), Some((2, 4)));
        assert_eq!(f("a{2,}b", "aaaaab"), Some((0, 6)));
        assert_eq!(f("x{0}y", "xy"), Some((1, 2)));
        assert_eq!(f("a.*b", "a1b2b3"), Some((0, 5)));
        assert_eq!(f("\\\\d+", "ab 123c"), Some((3, 6)));
        assert_eq!(f("\\\\w+", "  hi_9!"), Some((2, 6)));
        assert_eq!(f("\\\\s\\\\S", "a b"), Some((1, 3)));
        assert_eq!(f("\\\\D", "12x"), Some((2, 3)));
        assert_eq!(f("\\\\W", "ab-"), Some((2, 3)));
        assert_eq!(f("[a-c]+", "xxbcaz"), Some((2, 5)));
        assert_eq!(f("[^a-c]", "abcd"), Some((3, 4)));
        assert_eq!(f("[]a]+", "x]a]"), Some((1, 4)));
        assert_eq!(f("[^]]", "]]q"), Some((2, 3)));
        assert_eq!(f("[a-]+", "x-a-"), Some((1, 4)));
        assert_eq!(f("[-a]", "-"), Some((0, 1)));
        assert_eq!(f("[\\\\d_]+", "x1_2y"), Some((1, 4)));
        assert_eq!(f("[\\\\]]", "a]"), Some((1, 2)));
        assert_eq!(f("\\\\.\\\\*\\\\[", "a.*["), Some((1, 4)));
        assert_eq!(f("\\\\$", "a$"), Some((1, 2)));
        assert_eq!(f("a]", "a]"), Some((0, 2)));
    }

    #[test]
    fn unicode_bytes() {
        assert_eq!(f("é+", "caféé!"), Some((3, 7)));
        assert_eq!(f(".", "ñ"), Some((0, 2)));
        assert_eq!(f("[α-γ]", "xβ"), Some((1, 3)));
        assert_eq!(f("x$", "ñx"), Some((2, 3)));
        assert_eq!(f("\\\\w", "é1"), Some((2, 3)));
    }

    #[test]
    fn errors() {
        for p in ["*a", "a**", "a+?", "a{2}{3}", "+", "a{", "a{x}", "a{3,2}", "a{,2}", "[abc", "[z-a]", "a\\\\", "\\\\q", "\\\\1",
                  "a^", "^^a", "a$b", "$a", "a{12345}", "[\\\\D]"] {
            assert!(Regex::new(p).is_err(), "{p}");
        }
    }

    #[test]
    fn no_blowup() {
        let text = "a".repeat(2000);
        assert_eq!(f("a*a*a*a*a*a*a*b", &text), None);
        assert!(Regex::new("a{0,9999}a{0,9999}c").unwrap().find(&"a".repeat(3000)).is_none());
        assert!(!Regex::new("x.*y.*z.*w").unwrap().is_match(&"xyz".repeat(400)));
    }
''', '''
    #[test]
    fn smoke() {
        let re = Regex::new("ab+c").unwrap();
        assert_eq!(re.find("xxabbbc"), Some((2, 7)));
    }
'''))

# ------------------------------------------------------------------------------------------------ 3 arena tree
_TREE_BUG = d('''
    //! A tree stored in a vector, addressed by `NodeId`s.

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct NodeId(usize);

    #[derive(Debug, PartialEq, Eq)]
    pub enum TreeError {
        StaleId,
        Cycle,
        Root,
    }

    struct Node<T> {
        value: T,
        parent: Option<usize>,
        children: Vec<usize>,
    }

    pub struct Tree<T> {
        nodes: Vec<Option<Node<T>>>,
    }

    impl<T> Tree<T> {
        pub fn new(root: T) -> Self {
            Tree { nodes: vec![Some(Node { value: root, parent: None, children: vec![] })] }
        }

        pub fn root(&self) -> NodeId {
            NodeId(0)
        }

        pub fn add_child(&mut self, parent: NodeId, value: T) -> Result<NodeId, TreeError> {
            let id = self.nodes.len();
            self.nodes.push(Some(Node { value, parent: Some(parent.0), children: vec![] }));
            self.nodes[parent.0].as_mut().unwrap().children.push(id);
            Ok(NodeId(id))
        }

        pub fn get(&self, id: NodeId) -> Option<&T> {
            self.nodes.get(id.0).and_then(|n| n.as_ref()).map(|n| &n.value)
        }

        pub fn parent(&self, id: NodeId) -> Option<NodeId> {
            self.nodes[id.0].as_ref().and_then(|n| n.parent).map(NodeId)
        }

        pub fn children(&self, id: NodeId) -> Vec<NodeId> {
            self.nodes[id.0].as_ref().map(|n| n.children.iter().map(|&c| NodeId(c)).collect()).unwrap_or_default()
        }

        /// Remove `id` and all of its descendants.
        pub fn remove(&mut self, id: NodeId) -> Result<(), TreeError> {
            let parent = self.nodes[id.0].as_ref().unwrap().parent.unwrap();
            self.nodes[parent].as_mut().unwrap().children.retain(|&c| c != id.0);
            self.nodes[id.0] = None;
            Ok(())
        }

        /// Make `id` the last child of `new_parent`.
        pub fn move_to(&mut self, id: NodeId, new_parent: NodeId) -> Result<(), TreeError> {
            let old = self.nodes[id.0].as_ref().unwrap().parent.unwrap();
            self.nodes[old].as_mut().unwrap().children.retain(|&c| c != id.0);
            self.nodes[new_parent.0].as_mut().unwrap().children.push(id.0);
            self.nodes[id.0].as_mut().unwrap().parent = Some(new_parent.0);
            Ok(())
        }

        /// Pre-order traversal starting at `id`.
        pub fn preorder(&self, id: NodeId) -> Vec<NodeId> {
            let mut out = vec![id];
            for c in self.children(id) {
                out.extend(self.preorder(c));
            }
            out
        }

        pub fn len(&self) -> usize {
            self.nodes.len()
        }
    }
''')
_TREE_FIX = d('''
    //! A tree stored in a vector, addressed by `NodeId`s.

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct NodeId(usize, u32);

    #[derive(Debug, PartialEq, Eq)]
    pub enum TreeError {
        StaleId,
        Cycle,
        Root,
    }

    struct Node<T> {
        value: T,
        parent: Option<usize>,
        children: Vec<usize>,
    }

    struct Slot<T> {
        generation: u32,
        node: Option<Node<T>>,
    }

    pub struct Tree<T> {
        slots: Vec<Slot<T>>,
        free: Vec<usize>,
        live: usize,
    }

    impl<T> Tree<T> {
        pub fn new(root: T) -> Self {
            Tree { slots: vec![Slot { generation: 0, node: Some(Node { value: root, parent: None, children: vec![] }) }], free: vec![], live: 1 }
        }

        pub fn root(&self) -> NodeId {
            NodeId(0, 0)
        }

        fn node(&self, id: NodeId) -> Result<&Node<T>, TreeError> {
            match self.slots.get(id.0) {
                Some(s) if s.generation == id.1 => s.node.as_ref().ok_or(TreeError::StaleId),
                _ => Err(TreeError::StaleId),
            }
        }

        fn node_mut(&mut self, id: NodeId) -> Result<&mut Node<T>, TreeError> {
            match self.slots.get_mut(id.0) {
                Some(s) if s.generation == id.1 => s.node.as_mut().ok_or(TreeError::StaleId),
                _ => Err(TreeError::StaleId),
            }
        }

        fn id_of(&self, idx: usize) -> NodeId {
            NodeId(idx, self.slots[idx].generation)
        }

        pub fn add_child(&mut self, parent: NodeId, value: T) -> Result<NodeId, TreeError> {
            self.node(parent)?;
            let node = Node { value, parent: Some(parent.0), children: vec![] };
            let idx = if let Some(i) = self.free.pop() {
                self.slots[i].node = Some(node);
                i
            } else {
                self.slots.push(Slot { generation: 0, node: Some(node) });
                self.slots.len() - 1
            };
            self.node_mut(parent)?.children.push(idx);
            self.live += 1;
            Ok(self.id_of(idx))
        }

        pub fn get(&self, id: NodeId) -> Option<&T> {
            self.node(id).ok().map(|n| &n.value)
        }

        pub fn get_mut(&mut self, id: NodeId) -> Option<&mut T> {
            self.node_mut(id).ok().map(|n| &mut n.value)
        }

        pub fn parent(&self, id: NodeId) -> Option<NodeId> {
            self.node(id).ok().and_then(|n| n.parent).map(|p| self.id_of(p))
        }

        pub fn children(&self, id: NodeId) -> Vec<NodeId> {
            self.node(id).map(|n| n.children.iter().map(|&c| self.id_of(c)).collect()).unwrap_or_default()
        }

        /// Remove `id` and all of its descendants.
        pub fn remove(&mut self, id: NodeId) -> Result<(), TreeError> {
            let parent = self.node(id)?.parent.ok_or(TreeError::Root)?;
            self.slots[parent].node.as_mut().unwrap().children.retain(|&c| c != id.0);
            let mut stack = vec![id.0];
            while let Some(i) = stack.pop() {
                let n = self.slots[i].node.take().unwrap();
                stack.extend(n.children);
                self.slots[i].generation += 1;
                self.free.push(i);
                self.live -= 1;
            }
            Ok(())
        }

        /// Make `id` the last child of `new_parent`.
        pub fn move_to(&mut self, id: NodeId, new_parent: NodeId) -> Result<(), TreeError> {
            let old = self.node(id)?.parent.ok_or(TreeError::Root)?;
            self.node(new_parent)?;
            let mut cur = Some(new_parent.0);
            while let Some(c) = cur {
                if c == id.0 {
                    return Err(TreeError::Cycle);
                }
                cur = self.slots[c].node.as_ref().unwrap().parent;
            }
            self.slots[old].node.as_mut().unwrap().children.retain(|&c| c != id.0);
            self.slots[new_parent.0].node.as_mut().unwrap().children.push(id.0);
            self.slots[id.0].node.as_mut().unwrap().parent = Some(new_parent.0);
            Ok(())
        }

        /// Pre-order traversal starting at `id` (empty for a stale id).
        pub fn preorder(&self, id: NodeId) -> Vec<NodeId> {
            let mut out = Vec::new();
            if self.node(id).is_err() {
                return out;
            }
            let mut stack = vec![id.0];
            while let Some(i) = stack.pop() {
                out.push(self.id_of(i));
                let n = self.slots[i].node.as_ref().unwrap();
                stack.extend(n.children.iter().rev());
            }
            out
        }

        pub fn depth(&self, id: NodeId) -> Option<usize> {
            let mut d = 0;
            let mut cur = self.node(id).ok()?.parent;
            while let Some(c) = cur {
                d += 1;
                cur = self.slots[c].node.as_ref().unwrap().parent;
            }
            Some(d)
        }

        pub fn len(&self) -> usize {
            self.live
        }
    }
''')
TASKS.append(_t("arena-tree", "multi-bug", "arenatree", '''
    # arenatree: make the vector-backed tree safe

    `src/lib.rs` stores a tree in a `Vec` and hands out `NodeId`s. It panics, leaks removed subtrees and lets stale
    ids alias new nodes. Required behaviour (you may change `NodeId`'s private representation):

    - `add_child(parent, v)` appends `v` as the last child; a stale/unknown `parent` is `Err(TreeError::StaleId)`.
      Slots of removed nodes must be reused by later `add_child` calls (memory stays bounded), yet an id obtained
      before a removal must never refer to a node created afterwards: every accessor treats it as stale.
    - `get`, `get_mut`, `parent`, `children`, `depth` (root is 0) return `None`/empty for stale ids, never panic.
    - `remove(id)` deletes the node and its whole subtree; removing the root is `Err(Root)`, a stale id
      `Err(StaleId)`.
    - `move_to(id, new_parent)` re-parents a subtree as the last child of `new_parent`; moving the root is
      `Err(Root)`, moving a node under itself or one of its descendants is `Err(Cycle)`; nothing changes on error.
    - `preorder(id)` lists the subtree in pre-order (children in order); it must not overflow the stack on a
      100,000-deep chain. `len()` is the number of live nodes.
''', {"src/lib.rs": _TREE_BUG}, {"src/lib.rs": _TREE_FIX}, ["src/lib.rs"], '''
    #[test]
    fn structure_and_errors() {
        let mut t = Tree::new("root");
        let r = t.root();
        let a = t.add_child(r, "a").unwrap();
        let b = t.add_child(r, "b").unwrap();
        let a1 = t.add_child(a, "a1").unwrap();
        let a2 = t.add_child(a, "a2").unwrap();
        let a11 = t.add_child(a1, "a11").unwrap();
        assert_eq!(t.len(), 6);
        let names = |t: &Tree<&'static str>, id| t.preorder(id).iter().map(|&n| *t.get(n).unwrap()).collect::<Vec<_>>();
        assert_eq!(names(&t, r), vec!["root", "a", "a1", "a11", "a2", "b"]);
        assert_eq!(t.depth(a11), Some(3));
        assert_eq!(t.depth(r), Some(0));
        assert_eq!(t.move_to(a, a11), Err(TreeError::Cycle));
        assert_eq!(t.move_to(a, a), Err(TreeError::Cycle));
        assert_eq!(t.move_to(r, b), Err(TreeError::Root));
        assert_eq!(names(&t, r), vec!["root", "a", "a1", "a11", "a2", "b"]);
        assert_eq!(t.move_to(a1, b), Ok(()));
        assert_eq!(names(&t, r), vec!["root", "a", "a2", "b", "a1", "a11"]);
        assert_eq!(t.parent(a1), Some(b));
        assert_eq!(t.depth(a11), Some(3));
        assert_eq!(t.remove(r), Err(TreeError::Root));
        assert_eq!(t.remove(b), Ok(()));
        assert_eq!(t.len(), 3);
        for stale in [b, a1, a11] {
            assert_eq!(t.get(stale), None);
            assert_eq!(t.parent(stale), None);
            assert!(t.children(stale).is_empty());
            assert!(t.preorder(stale).is_empty());
            assert_eq!(t.depth(stale), None);
            assert_eq!(t.remove(stale), Err(TreeError::StaleId));
            assert_eq!(t.move_to(stale, r), Err(TreeError::StaleId));
            assert_eq!(t.move_to(a2, stale), Err(TreeError::StaleId));
            assert_eq!(t.add_child(stale, "x"), Err(TreeError::StaleId));
        }
        let n1 = t.add_child(a2, "n1").unwrap();
        let n2 = t.add_child(a2, "n2").unwrap();
        let n3 = t.add_child(r, "n3").unwrap();
        assert_eq!(t.get(b), None);
        assert_eq!(t.get(a1), None);
        assert_eq!(t.get(a11), None);
        assert_eq!(names(&t, r), vec!["root", "a", "a2", "n1", "n2", "n3"]);
        *t.get_mut(n3).unwrap() = "N3";
        assert_eq!(t.get(n3), Some(&"N3"));
        assert_eq!(t.get_mut(b), None);
        assert_eq!(t.children(a2), vec![n1, n2]);
    }

    #[test]
    fn slots_are_reused_and_deep_chains_work() {
        let mut t = Tree::new(0u32);
        let r = t.root();
        for round in 0..200 {
            let c = t.add_child(r, round).unwrap();
            for k in 0..50 {
                t.add_child(c, k).unwrap();
            }
            t.remove(c).unwrap();
        }
        assert_eq!(t.len(), 1);
        let mut cur = r;
        for i in 0..100_000u32 {
            cur = t.add_child(cur, i).unwrap();
        }
        assert_eq!(t.preorder(r).len(), 100_001);
        assert_eq!(t.depth(cur), Some(100_000));
        let first = t.children(r)[0];
        let leaf = t.add_child(r, 7).unwrap();
        assert_eq!(t.move_to(first, cur), Err(TreeError::Cycle));
        assert_eq!(t.move_to(first, leaf), Ok(()));
        assert_eq!(t.depth(cur), Some(100_001));
        t.remove(leaf).unwrap();
        assert_eq!(t.len(), 1);
        assert_eq!(t.preorder(r), vec![r]);
    }
''', '''
    #[test]
    fn smoke() {
        let mut t = Tree::new(1);
        let c = t.add_child(t.root(), 2).unwrap();
        assert_eq!(t.get(c), Some(&2));
        assert_eq!(t.preorder(t.root()).len(), 2);
    }
'''))

# ------------------------------------------------------------------------------------------------ 4 order book
_OB_STUB = d('''
    //! A price-time priority limit order book (see SPEC.md).

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Side {
        Buy,
        Sell,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Fill {
        pub maker: u64,
        pub taker: u64,
        pub price: u64,
        pub qty: u64,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum BookError {
        DuplicateId,
        ZeroQuantity,
    }

    #[derive(Default)]
    pub struct Book {}

    impl Book {
        pub fn new() -> Self {
            Book::default()
        }

        /// Submit a limit order (`price: Some(p)`) or a market order (`price: None`).
        pub fn submit(&mut self, _id: u64, _side: Side, _price: Option<u64>, _qty: u64) -> Result<Vec<Fill>, BookError> {
            unimplemented!()
        }

        pub fn cancel(&mut self, _id: u64) -> bool {
            unimplemented!()
        }

        pub fn best_bid(&self) -> Option<(u64, u64)> {
            unimplemented!()
        }

        pub fn best_ask(&self) -> Option<(u64, u64)> {
            unimplemented!()
        }
    }
''')
_OB_FIX = d('''
    //! A price-time priority limit order book (see SPEC.md).
    use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Side {
        Buy,
        Sell,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Fill {
        pub maker: u64,
        pub taker: u64,
        pub price: u64,
        pub qty: u64,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum BookError {
        DuplicateId,
        ZeroQuantity,
    }

    #[derive(Default)]
    pub struct Book {
        bids: BTreeMap<u64, VecDeque<(u64, u64)>>,
        asks: BTreeMap<u64, VecDeque<(u64, u64)>>,
        resting: HashMap<u64, (Side, u64)>,
        seen: HashSet<u64>,
    }

    impl Book {
        pub fn new() -> Self {
            Book::default()
        }

        /// Submit a limit order (`price: Some(p)`) or a market order (`price: None`).
        pub fn submit(&mut self, id: u64, side: Side, price: Option<u64>, qty: u64) -> Result<Vec<Fill>, BookError> {
            if qty == 0 {
                return Err(BookError::ZeroQuantity);
            }
            if !self.seen.insert(id) {
                return Err(BookError::DuplicateId);
            }
            let mut left = qty;
            let mut fills = Vec::new();
            loop {
                if left == 0 {
                    break;
                }
                let level = match side {
                    Side::Buy => self.asks.iter_mut().next(),
                    Side::Sell => self.bids.iter_mut().next_back(),
                };
                let Some((&lp, queue)) = level else { break };
                let crosses = match (side, price) {
                    (_, None) => true,
                    (Side::Buy, Some(p)) => lp <= p,
                    (Side::Sell, Some(p)) => lp >= p,
                };
                if !crosses {
                    break;
                }
                while left > 0 {
                    let Some(front) = queue.front_mut() else { break };
                    let q = front.1.min(left);
                    fills.push(Fill { maker: front.0, taker: id, price: lp, qty: q });
                    front.1 -= q;
                    left -= q;
                    if front.1 == 0 {
                        self.resting.remove(&front.0);
                        queue.pop_front();
                    }
                }
                if queue.is_empty() {
                    match side {
                        Side::Buy => self.asks.remove(&lp),
                        Side::Sell => self.bids.remove(&lp),
                    };
                }
            }
            if left > 0 {
                if let Some(p) = price {
                    let book = match side {
                        Side::Buy => &mut self.bids,
                        Side::Sell => &mut self.asks,
                    };
                    book.entry(p).or_default().push_back((id, left));
                    self.resting.insert(id, (side, p));
                }
            }
            Ok(fills)
        }

        pub fn cancel(&mut self, id: u64) -> bool {
            let Some((side, p)) = self.resting.remove(&id) else { return false };
            let book = match side {
                Side::Buy => &mut self.bids,
                Side::Sell => &mut self.asks,
            };
            let q = book.get_mut(&p).unwrap();
            q.retain(|o| o.0 != id);
            if q.is_empty() {
                book.remove(&p);
            }
            true
        }

        pub fn best_bid(&self) -> Option<(u64, u64)> {
            self.bids.iter().next_back().map(|(&p, q)| (p, q.iter().map(|o| o.1).sum()))
        }

        pub fn best_ask(&self) -> Option<(u64, u64)> {
            self.asks.iter().next().map(|(&p, q)| (p, q.iter().map(|o| o.1).sum()))
        }

        pub fn depth(&self, side: Side) -> Vec<(u64, u64)> {
            let lv = |(p, q): (&u64, &VecDeque<(u64, u64)>)| (*p, q.iter().map(|o| o.1).sum());
            match side {
                Side::Buy => self.bids.iter().rev().map(lv).collect(),
                Side::Sell => self.asks.iter().map(lv).collect(),
            }
        }
    }
''')
TASKS.append(_t("order-book", "implement", "book", '''
    # book: implement a limit order book

    Implement `Book` in `src/lib.rs` (you may add private fields and helpers).

    - `submit(id, side, price, qty)`: `qty == 0` is `Err(ZeroQuantity)`; an id that was ever submitted before
      (even if filled or cancelled) is `Err(DuplicateId)`; errors change nothing.
    - An incoming order matches against the opposite side while it crosses: a buy crosses asks priced `<=` its
      limit, a sell crosses bids priced `>=` its limit; a market order (`price: None`) crosses everything. Better
      prices match first (lowest ask / highest bid), and within a price level the order that rested first
      (time priority). Each match produces a `Fill { maker, taker, price, qty }` at the MAKER's price; fills are
      returned in execution order. Partially filled makers keep their place in the queue.
    - Any unfilled remainder of a limit order rests in the book at its limit price behind existing orders at that
      price; the remainder of a market order is discarded.
    - `cancel(id)` removes a resting order (remaining quantity) and returns `true`; otherwise `false`.
    - `best_bid()` / `best_ask()` return `(price, total resting quantity at that price)`.
    - `depth(side)` returns every level as `(price, total qty)`, best price first.
    - Operations must be O(log n) per touched level: tests replay 100k random orders.
''', {"src/lib.rs": _OB_STUB}, {"src/lib.rs": _OB_FIX}, ["src/lib.rs"], '''
    use std::collections::BTreeMap;

    fn fl(m: u64, t: u64, p: u64, q: u64) -> Fill {
        Fill { maker: m, taker: t, price: p, qty: q }
    }

    #[test]
    fn matching_rules() {
        let mut b = Book::new();
        assert_eq!(b.submit(1, Side::Sell, Some(101), 5), Ok(vec![]));
        assert_eq!(b.submit(2, Side::Sell, Some(100), 3), Ok(vec![]));
        assert_eq!(b.submit(3, Side::Sell, Some(100), 4), Ok(vec![]));
        assert_eq!(b.submit(4, Side::Buy, Some(99), 2), Ok(vec![]));
        assert_eq!(b.best_ask(), Some((100, 7)));
        assert_eq!(b.best_bid(), Some((99, 2)));
        assert_eq!(b.submit(5, Side::Buy, Some(101), 9), Ok(vec![fl(2, 5, 100, 3), fl(3, 5, 100, 4), fl(1, 5, 101, 2)]));
        assert_eq!(b.best_ask(), Some((101, 3)));
        assert_eq!(b.submit(6, Side::Buy, Some(100), 1), Ok(vec![]));
        assert_eq!(b.depth(Side::Buy), vec![(100, 1), (99, 2)]);
        assert_eq!(b.submit(7, Side::Sell, None, 10), Ok(vec![fl(6, 7, 100, 1), fl(4, 7, 99, 2)]));
        assert_eq!(b.best_bid(), None);
        assert_eq!(b.depth(Side::Sell), vec![(101, 3)]);
        assert_eq!(b.submit(7, Side::Buy, Some(1), 1), Err(BookError::DuplicateId));
        assert_eq!(b.submit(5, Side::Buy, Some(1), 1), Err(BookError::DuplicateId));
        assert_eq!(b.submit(8, Side::Buy, Some(1), 0), Err(BookError::ZeroQuantity));
        assert_eq!(b.submit(8, Side::Buy, Some(1), 1), Ok(vec![]));
        assert!(b.cancel(1));
        assert!(!b.cancel(1));
        assert!(!b.cancel(5));
        assert_eq!(b.best_ask(), None);
        assert_eq!(b.submit(9, Side::Buy, None, 5), Ok(vec![]));
        assert_eq!(b.best_bid(), Some((1, 1)));
        assert_eq!(b.submit(10, Side::Sell, Some(5), 2), Ok(vec![]));
        assert_eq!(b.submit(11, Side::Sell, Some(5), 2), Ok(vec![]));
        assert_eq!(b.submit(12, Side::Buy, Some(5), 1), Ok(vec![fl(10, 12, 5, 1)]));
        assert_eq!(b.submit(13, Side::Sell, Some(5), 1), Ok(vec![]));
        assert_eq!(b.submit(14, Side::Buy, Some(6), 4), Ok(vec![fl(10, 14, 5, 1), fl(11, 14, 5, 2), fl(13, 14, 5, 1)]));
        assert_eq!(b.submit(15, Side::Sell, Some(1), 3), Ok(vec![fl(8, 15, 1, 1)]));
        assert_eq!(b.best_ask(), Some((1, 2)));
        assert_eq!(b.best_bid(), None);
    }

    #[test]
    fn random_against_model() {
        // Naive model: vectors of (price, seq, id, qty) scanned linearly.
        let mut b = Book::new();
        let mut model: Vec<(Side, u64, u64, u64, u64)> = Vec::new();
        let mut s = 88172645463325252u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut seq = 0u64;
        for id in 1..=100_000u64 {
            let r = rnd();
            if r % 10 == 0 && !model.is_empty() {
                let k = (rnd() % model.len() as u64) as usize;
                let victim = model[k].3;
                assert!(b.cancel(victim));
                model.remove(k);
                continue;
            }
            let side = if r % 2 == 0 { Side::Buy } else { Side::Sell };
            let price = if r % 17 == 0 { None } else { Some(90 + rnd() % 21) };
            let orig = 1 + rnd() % 20;
            let mut qty = orig;
            let mut want = Vec::new();
            loop {
                if qty == 0 {
                    break;
                }
                let best = model
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.0 != side)
                    .filter(|(_, m)| match (side, price) {
                        (_, None) => true,
                        (Side::Buy, Some(p)) => m.1 <= p,
                        (Side::Sell, Some(p)) => m.1 >= p,
                    })
                    .min_by_key(|(_, m)| (if side == Side::Buy { m.1 } else { u64::MAX - m.1 }, m.2))
                    .map(|(i, _)| i);
                let Some(i) = best else { break };
                let q = model[i].4.min(qty);
                want.push(fl(model[i].3, id, model[i].1, q));
                model[i].4 -= q;
                qty -= q;
                if model[i].4 == 0 {
                    model.remove(i);
                }
            }
            if qty > 0 {
                if let Some(p) = price {
                    model.push((side, p, seq, id, qty));
                    seq += 1;
                }
            }
            assert_eq!(b.submit(id, side, price, orig), Ok(want));
            while model.len() > 300 {
                let victim = model.remove(0).3;
                assert!(b.cancel(victim));
            }
            let mut lv: BTreeMap<u64, u64> = BTreeMap::new();
            for m in model.iter().filter(|m| m.0 == Side::Buy) {
                *lv.entry(m.1).or_default() += m.4;
            }
            assert_eq!(b.best_bid(), lv.iter().next_back().map(|(&p, &q)| (p, q)));
        }
    }
''', '''
    #[test]
    fn smoke() {
        let mut b = Book::new();
        assert_eq!(b.submit(1, Side::Sell, Some(10), 5), Ok(vec![]));
        let fills = b.submit(2, Side::Buy, Some(10), 2).unwrap();
        assert_eq!(fills, vec![Fill { maker: 1, taker: 2, price: 10, qty: 2 }]);
        assert_eq!(b.best_ask(), Some((10, 3)));
    }
'''))

# ------------------------------------------------------------------------------------------------ 5 gap buffer
_GAP_BUG = d('''
    //! A gap buffer for a text editor. Cursor positions count characters, not bytes.

    pub struct GapBuffer {
        before: Vec<u8>,
        after: Vec<u8>, // stored reversed
    }

    impl GapBuffer {
        pub fn new() -> Self {
            GapBuffer { before: Vec::new(), after: Vec::new() }
        }

        pub fn from_str(s: &str) -> Self {
            let mut g = GapBuffer::new();
            g.insert_str(s);
            g
        }

        pub fn insert_str(&mut self, s: &str) {
            self.before.extend_from_slice(s.as_bytes());
        }

        pub fn cursor(&self) -> usize {
            self.before.len()
        }

        pub fn len(&self) -> usize {
            self.before.len() + self.after.len()
        }

        pub fn move_left(&mut self) -> bool {
            match self.before.pop() {
                Some(b) => {
                    self.after.push(b);
                    true
                }
                None => false,
            }
        }

        pub fn move_right(&mut self) -> bool {
            match self.after.pop() {
                Some(b) => {
                    self.before.push(b);
                    true
                }
                None => false,
            }
        }

        pub fn delete_back(&mut self) -> Option<char> {
            self.before.pop().map(|b| b as char)
        }

        pub fn delete_forward(&mut self) -> Option<char> {
            self.after.pop().map(|b| b as char)
        }

        pub fn set_cursor(&mut self, pos: usize) {
            while self.cursor() > pos {
                self.move_left();
            }
            while self.cursor() < pos {
                self.move_right();
            }
        }

        pub fn text(&self) -> String {
            let mut v = self.before.clone();
            v.extend(self.after.iter().rev());
            String::from_utf8(v).unwrap()
        }
    }
''')
_GAP_FIX = d('''
    //! A gap buffer for a text editor. Cursor positions count characters, not bytes.

    pub struct GapBuffer {
        before: Vec<char>,
        after: Vec<char>, // stored reversed
    }

    impl Default for GapBuffer {
        fn default() -> Self {
            Self::new()
        }
    }

    impl GapBuffer {
        pub fn new() -> Self {
            GapBuffer { before: Vec::new(), after: Vec::new() }
        }

        pub fn from_str(s: &str) -> Self {
            let mut g = GapBuffer::new();
            g.insert_str(s);
            g
        }

        pub fn insert_str(&mut self, s: &str) {
            self.before.extend(s.chars());
        }

        pub fn cursor(&self) -> usize {
            self.before.len()
        }

        pub fn len(&self) -> usize {
            self.before.len() + self.after.len()
        }

        pub fn move_left(&mut self) -> bool {
            match self.before.pop() {
                Some(c) => {
                    self.after.push(c);
                    true
                }
                None => false,
            }
        }

        pub fn move_right(&mut self) -> bool {
            match self.after.pop() {
                Some(c) => {
                    self.before.push(c);
                    true
                }
                None => false,
            }
        }

        pub fn delete_back(&mut self) -> Option<char> {
            self.before.pop()
        }

        pub fn delete_forward(&mut self) -> Option<char> {
            self.after.pop()
        }

        /// Move the cursor to character index `pos`, clamped to the text length; returns the new cursor.
        pub fn set_cursor(&mut self, pos: usize) -> usize {
            let pos = pos.min(self.len());
            if pos < self.before.len() {
                let moved: Vec<char> = self.before.drain(pos..).rev().collect();
                self.after.extend(moved);
            } else {
                let n = pos - self.before.len();
                let start = self.after.len() - n;
                let moved: Vec<char> = self.after.drain(start..).rev().collect();
                self.before.extend(moved);
            }
            self.before.len()
        }

        /// Move to the start of the previous word (skip whitespace, then non-whitespace).
        pub fn word_left(&mut self) -> usize {
            while self.before.last().map_or(false, |c| c.is_whitespace()) {
                self.move_left();
            }
            while self.before.last().map_or(false, |c| !c.is_whitespace()) {
                self.move_left();
            }
            self.cursor()
        }

        pub fn text(&self) -> String {
            let mut s: String = self.before.iter().collect();
            s.extend(self.after.iter().rev());
            s
        }
    }
''')
TASKS.append(_t("gap-buffer", "multi-bug-extend", "gapbuf", '''
    # gapbuf: make the gap buffer Unicode-correct and fast

    `src/lib.rs` is the text buffer of an editor. It stores bytes, so non-ASCII text gets split mid-character
    (garbled text and panics in `text()`). Required behaviour:

    - All positions and lengths count Unicode scalar values (`char`s): `cursor()`, `len()`, `set_cursor(pos)`.
    - `insert_str` inserts at the cursor and leaves the cursor after the inserted text; `delete_back` /
      `delete_forward` remove and return the char before / after the cursor (`None` at the edges).
    - `set_cursor(pos)` clamps `pos` to `len()`, returns the new cursor, and must cost O(distance moved) with
      bulk moves (tests jump around a 1,000,000-char buffer 2,000 times).
    - New: `word_left()` moves to the start of the previous word: first skip whitespace (`char::is_whitespace`)
      to the left, then non-whitespace; returns the new cursor.
    - `text()` returns the whole content.
''', {"src/lib.rs": _GAP_BUG}, {"src/lib.rs": _GAP_FIX}, ["src/lib.rs"], '''
    #[test]
    fn unicode_editing() {
        let mut g = GapBuffer::from_str("héllo wörld");
        assert_eq!(g.len(), 11);
        assert_eq!(g.cursor(), 11);
        assert_eq!(g.set_cursor(1), 1);
        assert_eq!(g.delete_forward(), Some('é'));
        g.insert_str("e\\u{301}");
        assert_eq!(g.text(), "he\\u{301}llo wörld");
        assert_eq!(g.cursor(), 3);
        assert_eq!(g.delete_back(), Some('\\u{301}'));
        assert_eq!(g.set_cursor(100), 11);
        assert_eq!(g.delete_back(), Some('d'));
        assert!(g.move_left());
        assert_eq!(g.delete_back(), Some('r'));
        assert_eq!(g.text(), "hello wöl");
        assert_eq!(g.set_cursor(0), 0);
        assert!(!g.move_left());
        assert_eq!(g.delete_back(), None);
        g.insert_str("🦀 ");
        assert_eq!(g.cursor(), 2);
        assert_eq!(g.text(), "🦀 hello wöl");
        assert!(g.move_right());
        assert_eq!(g.set_cursor(g.len()), 11);
        assert_eq!(g.delete_forward(), None);
        assert!(!g.move_right());
    }

    #[test]
    fn words() {
        let mut g = GapBuffer::from_str("let  x = fóo(bar)  \\t");
        assert_eq!(g.word_left(), 9);
        assert_eq!(g.word_left(), 7);
        assert_eq!(g.word_left(), 5);
        assert_eq!(g.word_left(), 0);
        assert_eq!(g.word_left(), 0);
        let mut e = GapBuffer::new();
        assert_eq!(e.word_left(), 0);
        assert_eq!(e.text(), "");
    }

    #[test]
    fn big_jumps() {
        let base: String = (0..1_000_000).map(|i| if i % 7 == 0 { 'ß' } else { 'a' }).collect();
        let mut g = GapBuffer::from_str(&base);
        let mut s = 12345u64;
        for _ in 0..2000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let p = (s >> 33) as usize % 1_000_001;
            assert_eq!(g.set_cursor(p), p);
        }
        g.set_cursor(7);
        g.insert_str("Z");
        assert_eq!(g.len(), 1_000_001);
        let t = g.text();
        assert_eq!(t.chars().nth(7), Some('Z'));
        assert_eq!(t.chars().nth(8), Some('ß'));
    }
''', '''
    #[test]
    fn smoke() {
        let mut g = GapBuffer::from_str("abc");
        g.set_cursor(1);
        g.insert_str("X");
        assert_eq!(g.text(), "aXbc");
    }
'''))

# ------------------------------------------------------------------------------------------------ 6 polynomial
_POLY_STUB = d('''
    //! Integer polynomials (see SPEC.md).
    use std::fmt;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Poly {
        coeffs: Vec<i64>, // coeffs[i] is the coefficient of x^i
    }

    impl Poly {
        pub fn new(coeffs: Vec<i64>) -> Poly {
            Poly { coeffs }
        }

        pub fn coeffs(&self) -> &[i64] {
            &self.coeffs
        }
    }

    impl fmt::Display for Poly {
        fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "{:?}", self.coeffs)
        }
    }
''')
_POLY_FIX = d('''
    //! Integer polynomials (see SPEC.md).
    use std::fmt;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Poly {
        coeffs: Vec<i64>, // coeffs[i] is the coefficient of x^i
    }

    #[derive(Debug, PartialEq, Eq)]
    pub struct Overflow;

    impl Poly {
        pub fn new(mut coeffs: Vec<i64>) -> Poly {
            while coeffs.last() == Some(&0) {
                coeffs.pop();
            }
            Poly { coeffs }
        }

        pub fn coeffs(&self) -> &[i64] {
            &self.coeffs
        }

        /// Degree; the zero polynomial has none.
        pub fn degree(&self) -> Option<usize> {
            if self.coeffs.is_empty() { None } else { Some(self.coeffs.len() - 1) }
        }

        pub fn add(&self, o: &Poly) -> Result<Poly, Overflow> {
            let n = self.coeffs.len().max(o.coeffs.len());
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let a = *self.coeffs.get(i).unwrap_or(&0);
                let b = *o.coeffs.get(i).unwrap_or(&0);
                v.push(a.checked_add(b).ok_or(Overflow)?);
            }
            Ok(Poly::new(v))
        }

        pub fn sub(&self, o: &Poly) -> Result<Poly, Overflow> {
            let n = self.coeffs.len().max(o.coeffs.len());
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let a = *self.coeffs.get(i).unwrap_or(&0);
                let b = *o.coeffs.get(i).unwrap_or(&0);
                v.push(a.checked_sub(b).ok_or(Overflow)?);
            }
            Ok(Poly::new(v))
        }

        pub fn mul(&self, o: &Poly) -> Result<Poly, Overflow> {
            if self.coeffs.is_empty() || o.coeffs.is_empty() {
                return Ok(Poly::new(vec![]));
            }
            let mut v = vec![0i128; self.coeffs.len() + o.coeffs.len() - 1];
            for (i, &a) in self.coeffs.iter().enumerate() {
                for (j, &b) in o.coeffs.iter().enumerate() {
                    v[i + j] = v[i + j].checked_add(a as i128 * b as i128).ok_or(Overflow)?;
                }
            }
            let out: Result<Vec<i64>, Overflow> = v.into_iter().map(|c| i64::try_from(c).map_err(|_| Overflow)).collect();
            Ok(Poly::new(out?))
        }

        pub fn eval(&self, x: i64) -> Result<i64, Overflow> {
            let mut acc: i64 = 0;
            for &c in self.coeffs.iter().rev() {
                acc = acc.checked_mul(x).and_then(|a| a.checked_add(c)).ok_or(Overflow)?;
            }
            Ok(acc)
        }

        pub fn derivative(&self) -> Result<Poly, Overflow> {
            let mut v = Vec::new();
            for (i, &c) in self.coeffs.iter().enumerate().skip(1) {
                v.push(c.checked_mul(i as i64).ok_or(Overflow)?);
            }
            Ok(Poly::new(v))
        }
    }

    impl fmt::Display for Poly {
        fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
            if self.coeffs.is_empty() {
                return write!(f, "0");
            }
            let mut first = true;
            for (i, &c) in self.coeffs.iter().enumerate().rev() {
                if c == 0 {
                    continue;
                }
                let neg = c < 0;
                let mag = c.unsigned_abs();
                if first {
                    if neg {
                        write!(f, "-")?;
                    }
                } else {
                    write!(f, "{}", if neg { " - " } else { " + " })?;
                }
                first = false;
                if mag != 1 || i == 0 {
                    write!(f, "{}", mag)?;
                }
                match i {
                    0 => {}
                    1 => write!(f, "x")?,
                    _ => write!(f, "x^{}", i)?,
                }
            }
            Ok(())
        }
    }
''')
TASKS.append(_t("int-polynomial", "implement", "poly", '''
    # poly: implement integer polynomial arithmetic

    `Poly` in `src/lib.rs` holds `i64` coefficients, lowest degree first. Implement:

    - `Poly::new(coeffs)` drops trailing zero coefficients, so equal polynomials compare equal and the zero
      polynomial has no coefficients. `degree()` returns `None` for zero.
    - `add`, `sub`, `mul`, `eval(x)` (Horner) and `derivative()` return `Result<_, Overflow>` (a public unit struct
      `Overflow`) and must report overflow of any `i64` result or intermediate instead of panicking or wrapping.
      `mul` may only fail if a final coefficient does not fit in `i64` (sum in a wider type).
    - `Display`: terms from the highest degree down, skipping zero terms, joined with ` + ` / ` - ` (a leading
      negative term is written `-` with no space). Coefficient 1 or -1 is omitted except for the constant term;
      `x` for degree 1 and `x^n` above. The zero polynomial prints `0`. Example: `3x^2 - x + 1`, `-x^3 + 5`,
      `x`, `-1`. `i64::MIN` coefficients must print correctly.
''', {"src/lib.rs": _POLY_STUB}, {"src/lib.rs": _POLY_FIX}, ["src/lib.rs"], '''
    fn p(v: &[i64]) -> Poly {
        Poly::new(v.to_vec())
    }

    #[test]
    fn display() {
        assert_eq!(p(&[1, -1, 3]).to_string(), "3x^2 - x + 1");
        assert_eq!(p(&[5, 0, 0, -1]).to_string(), "-x^3 + 5");
        assert_eq!(p(&[0, 1]).to_string(), "x");
        assert_eq!(p(&[-1]).to_string(), "-1");
        assert_eq!(p(&[1]).to_string(), "1");
        assert_eq!(p(&[]).to_string(), "0");
        assert_eq!(p(&[0, 0, 0]).to_string(), "0");
        assert_eq!(p(&[0, -2, 0, 1]).to_string(), "x^3 - 2x");
        assert_eq!(p(&[-7, 0, -1]).to_string(), "-x^2 - 7");
        assert_eq!(p(&[i64::MIN, i64::MIN]).to_string(), "-9223372036854775808x - 9223372036854775808");
        assert_eq!(p(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12]).to_string(), "12x^10");
    }

    #[test]
    fn arithmetic() {
        assert_eq!(p(&[1, 2, 0]), p(&[1, 2]));
        assert_eq!(p(&[0, 0]).coeffs(), &[] as &[i64]);
        assert_eq!(p(&[]).degree(), None);
        assert_eq!(p(&[3, 0, 1]).degree(), Some(2));
        assert_eq!(p(&[1, 2]).add(&p(&[-1, -2, 3])), Ok(p(&[0, 0, 3])));
        assert_eq!(p(&[1, 2]).sub(&p(&[1, 2])), Ok(p(&[])));
        assert_eq!(p(&[1, 1]).mul(&p(&[-1, 1])), Ok(p(&[-1, 0, 1])));
        assert_eq!(p(&[]).mul(&p(&[1, 2])), Ok(p(&[])));
        assert_eq!(p(&[2, 0, 3]).eval(-2), Ok(14));
        assert_eq!(p(&[]).eval(5), Ok(0));
        assert_eq!(p(&[7, 3, 0, 4]).derivative(), Ok(p(&[3, 0, 12])));
        assert_eq!(p(&[7]).derivative(), Ok(p(&[])));
        assert_eq!(p(&[i64::MAX]).add(&p(&[1])), Err(Overflow));
        assert_eq!(p(&[i64::MIN]).sub(&p(&[1])), Err(Overflow));
        assert_eq!(p(&[i64::MAX, 1]).mul(&p(&[2])), Err(Overflow));
        assert_eq!(p(&[0, 1]).eval(i64::MIN), Ok(i64::MIN));
        assert_eq!(p(&[0, 0, 1]).eval(1 << 32), Err(Overflow));
        assert_eq!(p(&[0, i64::MAX / 2 + 1]).derivative(), Ok(p(&[i64::MAX / 2 + 1])));
        assert_eq!(p(&[0, 0, i64::MAX / 2 + 1]).derivative(), Err(Overflow));
        // intermediate overflow that cancels out in the final sum is fine for mul
        let a = p(&[i64::MAX, i64::MAX]);
        let b = p(&[1, -1]);
        assert_eq!(a.mul(&b), Ok(p(&[i64::MAX, 0, -i64::MAX])));
        let big = p(&[1 << 40, 1 << 40]);
        assert_eq!(big.mul(&p(&[1 << 30, -(1 << 30)])), Err(Overflow));
        assert_eq!(p(&[3, 1]).eval(-3), Ok(0));
        // (x+1)^20 coefficients are binomials
        let mut acc = p(&[1]);
        for _ in 0..20 {
            acc = acc.mul(&p(&[1, 1])).unwrap();
        }
        assert_eq!(acc.coeffs()[10], 184756);
        assert_eq!(acc.eval(1), Ok(1 << 20));
        assert_eq!(acc.derivative().unwrap().eval(1), Ok(20 << 19));
    }
''', '''
    #[test]
    fn smoke() {
        let a = Poly::new(vec![1, 2]);
        assert_eq!(a.to_string(), "2x + 1");
    }
'''))

# ------------------------------------------------------------------------------------------------ 7 timer wheel
_TW_BUG = d('''
    //! A hashed timer wheel: schedule ids at future ticks, then advance time to collect expired ids.

    #[derive(Debug, PartialEq, Eq)]
    pub enum TimerError {
        InPast,
        Duplicate,
    }

    pub struct Wheel {
        slots: Vec<Vec<(u64, u64)>>, // (deadline, id)
        now: u64,
    }

    impl Wheel {
        pub fn new(slots: usize) -> Wheel {
            Wheel { slots: vec![Vec::new(); slots], now: 0 }
        }

        pub fn now(&self) -> u64 {
            self.now
        }

        pub fn schedule(&mut self, id: u64, deadline: u64) -> Result<(), TimerError> {
            let n = self.slots.len() as u64;
            self.slots[(deadline % n) as usize].push((deadline, id));
            Ok(())
        }

        pub fn cancel(&mut self, id: u64) -> bool {
            for s in &mut self.slots {
                if let Some(i) = s.iter().position(|e| e.1 == id) {
                    s.remove(i);
                    return true;
                }
            }
            false
        }

        /// Advance to tick `to` and return the ids that expired, in firing order.
        pub fn advance(&mut self, to: u64) -> Vec<u64> {
            let n = self.slots.len() as u64;
            let mut out = Vec::new();
            while self.now < to {
                self.now += 1;
                let slot = &mut self.slots[(self.now % n) as usize];
                out.extend(slot.drain(..).map(|e| e.1));
            }
            out
        }
    }
''')
_TW_FIX = d('''
    //! A hashed timer wheel: schedule ids at future ticks, then advance time to collect expired ids.
    use std::collections::HashMap;

    #[derive(Debug, PartialEq, Eq)]
    pub enum TimerError {
        InPast,
        Duplicate,
    }

    pub struct Wheel {
        slots: Vec<Vec<(u64, u64, u64)>>, // (deadline, seq, id)
        now: u64,
        seq: u64,
        index: HashMap<u64, u64>, // id -> deadline
    }

    impl Wheel {
        pub fn new(slots: usize) -> Wheel {
            assert!(slots > 0, "a wheel needs at least one slot");
            Wheel { slots: vec![Vec::new(); slots], now: 0, seq: 0, index: HashMap::new() }
        }

        pub fn now(&self) -> u64 {
            self.now
        }

        pub fn len(&self) -> usize {
            self.index.len()
        }

        pub fn schedule(&mut self, id: u64, deadline: u64) -> Result<(), TimerError> {
            if deadline <= self.now {
                return Err(TimerError::InPast);
            }
            if self.index.contains_key(&id) {
                return Err(TimerError::Duplicate);
            }
            let n = self.slots.len() as u64;
            self.slots[(deadline % n) as usize].push((deadline, self.seq, id));
            self.seq += 1;
            self.index.insert(id, deadline);
            Ok(())
        }

        pub fn cancel(&mut self, id: u64) -> bool {
            let Some(dl) = self.index.remove(&id) else { return false };
            let n = self.slots.len() as u64;
            let s = &mut self.slots[(dl % n) as usize];
            let i = s.iter().position(|e| e.2 == id).unwrap();
            s.swap_remove(i);
            true
        }

        /// Advance to tick `to` and return the ids that expired, in firing order.
        pub fn advance(&mut self, to: u64) -> Vec<u64> {
            let n = self.slots.len() as u64;
            let mut out = Vec::new();
            if to <= self.now {
                return out;
            }
            // Jump directly when the gap spans the whole wheel: visit each slot once.
            let span = (to - self.now).min(n);
            let mut fired: Vec<(u64, u64, u64)> = Vec::new();
            for k in 1..=span {
                let idx = ((self.now + k) % n) as usize;
                let slot = &mut self.slots[idx];
                let mut i = 0;
                while i < slot.len() {
                    if slot[i].0 <= to {
                        fired.push(slot.swap_remove(i));
                    } else {
                        i += 1;
                    }
                }
            }
            fired.sort();
            for (_, _, id) in fired {
                self.index.remove(&id);
                out.push(id);
            }
            self.now = to;
            out
        }
    }
''')
TASKS.append(_t("timer-wheel", "multi-bug", "wheel", '''
    # wheel: fix the hashed timer wheel

    `src/lib.rs` implements a hashed timer wheel with a fixed number of slots; a timer with deadline `d` lives
    in slot `d % slots`. Bugs: timers more than one revolution away fire early, firing order is arbitrary,
    scheduling in the past is accepted, duplicates are allowed, and a long `advance` is slow. Required:

    - `schedule(id, deadline)`: `deadline <= now()` is `Err(InPast)`; an id that is still pending is
      `Err(Duplicate)` (it can be reused after it fired or was cancelled).
    - `cancel(id)` removes a pending timer (`true`) or returns `false`; it must not scan every slot.
    - `advance(to)` sets `now()` to `to` (no-op if `to <= now()`) and returns the ids of every timer with
      `deadline <= to`, ordered by deadline and then by scheduling order. Timers whose deadline is still in the
      future stay pending, however many revolutions away.
    - `advance` must cost O(min(to - now, slots) + timers inspected): tests advance by 10^15 ticks.
    - `len()` returns the number of pending timers.
''', {"src/lib.rs": _TW_BUG}, {"src/lib.rs": _TW_FIX}, ["src/lib.rs"], '''
    #[test]
    fn ordering_and_revolutions() {
        let mut w = Wheel::new(8);
        assert_eq!(w.schedule(1, 0), Err(TimerError::InPast));
        w.schedule(10, 20).unwrap();
        w.schedule(11, 4).unwrap();
        w.schedule(12, 12).unwrap();
        w.schedule(13, 4).unwrap();
        w.schedule(14, 3).unwrap();
        assert_eq!(w.schedule(11, 9), Err(TimerError::Duplicate));
        assert_eq!(w.len(), 5);
        assert_eq!(w.advance(4), vec![14, 11, 13]);
        assert_eq!(w.now(), 4);
        assert_eq!(w.schedule(15, 4), Err(TimerError::InPast));
        w.schedule(11, 5).unwrap();
        assert_eq!(w.advance(4), Vec::<u64>::new());
        assert_eq!(w.advance(2), Vec::<u64>::new());
        assert_eq!(w.now(), 4);
        assert_eq!(w.advance(11), vec![11]);
        assert!(w.cancel(12));
        assert!(!w.cancel(12));
        assert!(!w.cancel(99));
        assert_eq!(w.advance(19), Vec::<u64>::new());
        assert_eq!(w.len(), 1);
        assert_eq!(w.advance(1000), vec![10]);
        assert_eq!(w.len(), 0);
    }

    #[test]
    fn huge_jumps_and_model() {
        let mut w = Wheel::new(64);
        w.schedule(1, 1_000_000_000_000_000).unwrap();
        w.schedule(2, 999_999_999_999_999).unwrap();
        w.schedule(3, 64).unwrap();
        assert_eq!(w.advance(999_999_999_999_998), vec![3]);
        assert_eq!(w.advance(1_000_000_000_000_000), vec![2, 1]);
        let mut w = Wheel::new(16);
        let mut model: Vec<(u64, u64, u64)> = Vec::new();
        let mut s = 7u64;
        let mut seq = 0;
        let mut next_id = 0u64;
        for _ in 0..20000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = s >> 33;
            match r % 4 {
                0 | 1 => {
                    let dl = w.now() + 1 + (r >> 3) % 100;
                    w.schedule(next_id, dl).unwrap();
                    model.push((dl, seq, next_id));
                    seq += 1;
                    next_id += 1;
                }
                2 => {
                    if !model.is_empty() {
                        let k = (r >> 5) as usize % model.len();
                        let id = model[k].2;
                        assert!(w.cancel(id));
                        model.remove(k);
                    }
                }
                _ => {
                    let to = w.now() + (r >> 7) % 40;
                    let mut due: Vec<(u64, u64, u64)> = model.iter().cloned().filter(|m| m.0 <= to).collect();
                    due.sort();
                    model.retain(|m| m.0 > to);
                    assert_eq!(w.advance(to), due.iter().map(|m| m.2).collect::<Vec<_>>());
                }
            }
            assert_eq!(w.len(), model.len());
        }
    }
''', '''
    #[test]
    fn smoke() {
        let mut w = Wheel::new(8);
        w.schedule(7, 3).unwrap();
        assert_eq!(w.advance(5), vec![7]);
    }
'''))

# ------------------------------------------------------------------------------------------------ 8 ascii table
_TAB_STUB = d('''
    //! Render plain-text tables (see SPEC.md).

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Align {
        Left,
        Right,
        Center,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum TableError {
        TooManyCells { row: usize },
        BadCell { row: usize, col: usize },
        NoColumns,
    }

    pub fn render(_headers: &[&str], _align: &[Align], _rows: &[Vec<String>]) -> Result<String, TableError> {
        unimplemented!()
    }
''')
_TAB_FIX = d('''
    //! Render plain-text tables (see SPEC.md).

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Align {
        Left,
        Right,
        Center,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum TableError {
        TooManyCells { row: usize },
        BadCell { row: usize, col: usize },
        NoColumns,
    }

    fn width(s: &str) -> usize {
        s.chars().count()
    }

    fn pad(s: &str, w: usize, a: Align) -> String {
        let gap = w - width(s);
        let (l, r) = match a {
            Align::Left => (0, gap),
            Align::Right => (gap, 0),
            Align::Center => (gap / 2, gap - gap / 2),
        };
        format!("{}{}{}", " ".repeat(l), s, " ".repeat(r))
    }

    pub fn render(headers: &[&str], align: &[Align], rows: &[Vec<String>]) -> Result<String, TableError> {
        let n = headers.len();
        if n == 0 {
            return Err(TableError::NoColumns);
        }
        let bad = |s: &str| s.chars().any(|c| c.is_control());
        for (c, h) in headers.iter().enumerate() {
            if bad(h) {
                return Err(TableError::BadCell { row: 0, col: c });
            }
        }
        for (r, row) in rows.iter().enumerate() {
            if row.len() > n {
                return Err(TableError::TooManyCells { row: r + 1 });
            }
            for (c, cell) in row.iter().enumerate() {
                if bad(cell) {
                    return Err(TableError::BadCell { row: r + 1, col: c });
                }
            }
        }
        let mut w: Vec<usize> = headers.iter().map(|h| width(h)).collect();
        for row in rows {
            for (c, cell) in row.iter().enumerate() {
                w[c] = w[c].max(width(cell));
            }
        }
        let al = |c: usize| *align.get(c).unwrap_or(&Align::Left);
        let rule = |ch: char| {
            let mut s = String::from("+");
            for &x in &w {
                s.push_str(&ch.to_string().repeat(x + 2));
                s.push('+');
            }
            s
        };
        let line = |cells: Vec<&str>, header: bool| {
            let mut s = String::from("|");
            for c in 0..n {
                let a = if header { Align::Left } else { al(c) };
                s.push(' ');
                s.push_str(&pad(cells.get(c).copied().unwrap_or(""), w[c], a));
                s.push_str(" |");
            }
            s
        };
        let mut out = vec![rule('-'), line(headers.to_vec(), true), rule('=')];
        for row in rows {
            out.push(line(row.iter().map(|s| s.as_str()).collect(), false));
        }
        out.push(rule('-'));
        Ok(out.join("\\n") + "\\n")
    }
''')
TASKS.append(_t("text-table", "implement", "table", '''
    # table: render plain-text tables

    Implement `render(headers, align, rows)` in `src/lib.rs`. Exact format (every line ends with `\\n`):

    ```
    +------+-----+
    | name | qty |
    +======+=====+
    | pear |   3 |
    | fig  |  12 |
    +------+-----+
    ```

    - Column width is the maximum number of `char`s over the header and every cell of that column; each cell is
      padded to it with one extra space on each side between `|` borders.
    - Headers are always left-aligned. Body cells use `align[c]` (`Left`, `Right`, or `Center`; Center puts the
      extra space of an odd gap on the right). Columns without an entry in `align` are `Left`.
    - Rows with fewer cells than headers are padded with empty cells. Errors: no headers -> `NoColumns`; a row with
      more cells than headers -> `TooManyCells { row }`; any header or cell containing a control character
      (`char::is_control`, e.g. `\\n` or `\\t`) -> `BadCell { row, col }`. `row` is 0 for the header line and
      `i + 1` for `rows[i]`; the first error in reading order (header, then rows top to bottom) wins.
    - A table with no rows still has the header and both rules.
''', {"src/lib.rs": _TAB_STUB}, {"src/lib.rs": _TAB_FIX}, ["src/lib.rs"], '''
    fn r(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn format() {
        let out = render(&["name", "qty"], &[Align::Left, Align::Right], &[r(&["pear", "3"]), r(&["fig", "12"])]).unwrap();
        assert_eq!(out, "+------+-----+\\n| name | qty |\\n+======+=====+\\n| pear |   3 |\\n| fig  |  12 |\\n+------+-----+\\n");
        let out = render(&["a", "bb", "c"], &[Align::Center], &[r(&["xyzw", "1"]), r(&[]), r(&["é"])]).unwrap();
        assert_eq!(out, concat!(
            "+------+----+---+\\n",
            "| a    | bb | c |\\n",
            "+======+====+===+\\n",
            "| xyzw | 1  |   |\\n",
            "|      |    |   |\\n",
            "|  é   |    |   |\\n",
            "+------+----+---+\\n"));
        let out = render(&["h"], &[], &[]).unwrap();
        assert_eq!(out, "+---+\\n| h |\\n+===+\\n+---+\\n");
        let out = render(&["", "ü"], &[Align::Right, Align::Center], &[r(&["", "abc"])]).unwrap();
        assert_eq!(out, "+--+-----+\\n|  | ü   |\\n+==+=====+\\n|  | abc |\\n+--+-----+\\n");
        let out = render(&["x"], &[Align::Center], &[r(&["ab"]), r(&["abcde"])]).unwrap();
        assert_eq!(out, "+-------+\\n| x     |\\n+=======+\\n|  ab   |\\n| abcde |\\n+-------+\\n");
    }

    #[test]
    fn errors() {
        assert_eq!(render(&[], &[], &[]), Err(TableError::NoColumns));
        assert_eq!(render(&["a"], &[], &[r(&["1"]), r(&["1", "2"])]), Err(TableError::TooManyCells { row: 2 }));
        assert_eq!(render(&["a", "b\\tc"], &[], &[r(&["1\\n"])]), Err(TableError::BadCell { row: 0, col: 1 }));
        assert_eq!(render(&["a", "b"], &[], &[r(&["ok", "x\\u{7}"]), r(&["1", "2", "3"])]), Err(TableError::BadCell { row: 1, col: 1 }));
        assert_eq!(render(&["a"], &[], &[r(&["1", "2"]), r(&["\\n"])]), Err(TableError::TooManyCells { row: 1 }));
    }
''', '''
    #[test]
    fn smoke() {
        let out = render(&["a"], &[Align::Left], &[vec!["x".to_string()]]).unwrap();
        assert!(out.starts_with("+---+"));
    }
'''))

# ------------------------------------------------------------------------------------------------ 9 bitset
_BS_BUG = d('''
    //! A fixed-length bit set.

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct BitSet {
        words: Vec<u64>,
        len: usize,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum BitSetError {
        OutOfRange,
        LengthMismatch,
    }

    impl BitSet {
        pub fn new(len: usize) -> BitSet {
            BitSet { words: vec![0; len / 64 + 1], len }
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn set(&mut self, i: usize, on: bool) -> Result<(), BitSetError> {
            if on {
                self.words[i / 64] |= 1 << (i % 64);
            } else {
                self.words[i / 64] &= !(1 << (i % 64));
            }
            Ok(())
        }

        pub fn get(&self, i: usize) -> bool {
            self.words[i / 64] >> (i % 64) & 1 == 1
        }

        pub fn count(&self) -> usize {
            self.words.iter().map(|w| w.count_ones() as usize).sum()
        }

        /// Flip every bit.
        pub fn invert(&mut self) {
            for w in &mut self.words {
                *w = !*w;
            }
        }

        pub fn union_with(&mut self, o: &BitSet) -> Result<(), BitSetError> {
            for (a, b) in self.words.iter_mut().zip(&o.words) {
                *a |= b;
            }
            Ok(())
        }

        pub fn intersect_with(&mut self, o: &BitSet) -> Result<(), BitSetError> {
            for (a, b) in self.words.iter_mut().zip(&o.words) {
                *a &= b;
            }
            Ok(())
        }

        /// Number of set bits strictly before position `i`.
        pub fn rank(&self, i: usize) -> usize {
            (0..=i).filter(|&k| self.get(k)).count()
        }

        /// Position of the `k`-th set bit (0-based).
        pub fn select(&self, k: usize) -> Option<usize> {
            (0..self.len).filter(|&i| self.get(i)).nth(k)
        }

        pub fn ones(&self) -> Vec<usize> {
            (0..self.len).filter(|&i| self.get(i)).collect()
        }
    }
''')
_BS_FIX = d('''
    //! A fixed-length bit set.

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct BitSet {
        words: Vec<u64>,
        len: usize,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum BitSetError {
        OutOfRange,
        LengthMismatch,
    }

    impl BitSet {
        pub fn new(len: usize) -> BitSet {
            BitSet { words: vec![0; (len + 63) / 64], len }
        }

        pub fn len(&self) -> usize {
            self.len
        }

        fn trim(&mut self) {
            let r = self.len % 64;
            if r != 0 {
                if let Some(w) = self.words.last_mut() {
                    *w &= (1u64 << r) - 1;
                }
            }
        }

        pub fn set(&mut self, i: usize, on: bool) -> Result<(), BitSetError> {
            if i >= self.len {
                return Err(BitSetError::OutOfRange);
            }
            if on {
                self.words[i / 64] |= 1u64 << (i % 64);
            } else {
                self.words[i / 64] &= !(1u64 << (i % 64));
            }
            Ok(())
        }

        pub fn get(&self, i: usize) -> bool {
            i < self.len && (self.words[i / 64] >> (i % 64)) & 1 == 1
        }

        pub fn count(&self) -> usize {
            self.words.iter().map(|w| w.count_ones() as usize).sum()
        }

        /// Flip every bit.
        pub fn invert(&mut self) {
            for w in &mut self.words {
                *w = !*w;
            }
            self.trim();
        }

        pub fn union_with(&mut self, o: &BitSet) -> Result<(), BitSetError> {
            if self.len != o.len {
                return Err(BitSetError::LengthMismatch);
            }
            for (a, b) in self.words.iter_mut().zip(&o.words) {
                *a |= b;
            }
            Ok(())
        }

        pub fn intersect_with(&mut self, o: &BitSet) -> Result<(), BitSetError> {
            if self.len != o.len {
                return Err(BitSetError::LengthMismatch);
            }
            for (a, b) in self.words.iter_mut().zip(&o.words) {
                *a &= b;
            }
            Ok(())
        }

        /// Number of set bits strictly before position `i` (`i` may be up to `len`).
        pub fn rank(&self, i: usize) -> Result<usize, BitSetError> {
            if i > self.len {
                return Err(BitSetError::OutOfRange);
            }
            let full: usize = self.words[..i / 64].iter().map(|w| w.count_ones() as usize).sum();
            let r = i % 64;
            let part = if r == 0 { 0 } else { (self.words[i / 64] & ((1u64 << r) - 1)).count_ones() as usize };
            Ok(full + part)
        }

        /// Position of the `k`-th set bit (0-based).
        pub fn select(&self, mut k: usize) -> Option<usize> {
            for (wi, &w) in self.words.iter().enumerate() {
                let c = w.count_ones() as usize;
                if k < c {
                    let mut x = w;
                    for _ in 0..k {
                        x &= x - 1;
                    }
                    return Some(wi * 64 + x.trailing_zeros() as usize);
                }
                k -= c;
            }
            None
        }

        pub fn ones(&self) -> Vec<usize> {
            let mut out = Vec::new();
            for (wi, &w) in self.words.iter().enumerate() {
                let mut x = w;
                while x != 0 {
                    out.push(wi * 64 + x.trailing_zeros() as usize);
                    x &= x - 1;
                }
            }
            out
        }
    }
''')
TASKS.append(_t("rank-select-bitset", "multi-bug", "bitset", '''
    # bitset: fix the bit set and make rank/select fast

    `src/lib.rs` implements a fixed-length `BitSet`. It panics on edge lengths, counts phantom bits after
    `invert`, accepts mismatched lengths and is O(n) per query. Required:

    - `new(len)` for any `len` (including 0 and exact multiples of 64). Bits at positions `>= len` never exist:
      `count`, `ones`, `select`, equality, and `invert` must behave as if they were not there.
    - `set(i, on)` returns `Err(OutOfRange)` for `i >= len`; `get(i)` is `false` for `i >= len`.
    - `union_with` / `intersect_with` require equal lengths, else `Err(LengthMismatch)` (and nothing changes).
    - `rank(i) -> Result<usize, _>` is the number of set bits strictly before `i`, for `0 <= i <= len` (else
      `Err(OutOfRange)`). `select(k)` is the position of the k-th set bit (0-based) or `None`.
      Both must work word-at-a-time (tests run 10^5 queries on 10^6 bits).
    - `ones()` lists set positions in ascending order.
''', {"src/lib.rs": _BS_BUG}, {"src/lib.rs": _BS_FIX}, ["src/lib.rs"], '''
    #[test]
    fn edges() {
        for n in [0usize, 1, 63, 64, 65, 128, 130] {
            let mut b = BitSet::new(n);
            assert_eq!(b.count(), 0);
            assert_eq!(b.set(n, true), Err(BitSetError::OutOfRange));
            assert!(!b.get(n));
            b.invert();
            assert_eq!(b.count(), n);
            assert_eq!(b.ones(), (0..n).collect::<Vec<_>>());
            assert_eq!(b.rank(n), Ok(n));
            assert_eq!(b.rank(n + 1), Err(BitSetError::OutOfRange));
            assert_eq!(b.select(n), None);
            if n > 0 {
                assert_eq!(b.select(n - 1), Some(n - 1));
            }
            b.invert();
            assert_eq!(b, BitSet::new(n));
        }
        let mut a = BitSet::new(70);
        let mut b = BitSet::new(70);
        a.set(3, true).unwrap();
        a.set(69, true).unwrap();
        b.set(69, true).unwrap();
        b.set(64, true).unwrap();
        let mut c = a.clone();
        c.intersect_with(&b).unwrap();
        assert_eq!(c.ones(), vec![69]);
        c.union_with(&a).unwrap();
        assert_eq!(c.ones(), vec![3, 69]);
        assert_eq!(c.union_with(&BitSet::new(71)), Err(BitSetError::LengthMismatch));
        assert_eq!(c.intersect_with(&BitSet::new(64)), Err(BitSetError::LengthMismatch));
        assert_eq!(c.ones(), vec![3, 69]);
        assert_eq!(a.rank(0), Ok(0));
        assert_eq!(a.rank(3), Ok(0));
        assert_eq!(a.rank(4), Ok(1));
        assert_eq!(a.rank(70), Ok(2));
        assert_eq!(a.select(0), Some(3));
        assert_eq!(a.select(1), Some(69));
        assert_eq!(a.select(2), None);
        a.set(3, false).unwrap();
        assert_eq!(a.ones(), vec![69]);
    }

    #[test]
    fn fast_rank_select() {
        let n = 1_000_000;
        let mut b = BitSet::new(n);
        let mut s = 99u64;
        let mut pos = Vec::new();
        for i in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            if (s >> 60) < 3 {
                b.set(i, true).unwrap();
                pos.push(i);
            }
        }
        assert_eq!(b.count(), pos.len());
        assert_eq!(b.ones(), pos);
        for q in 0..100_000usize {
            let k = (q * 7919) % pos.len();
            assert_eq!(b.select(k), Some(pos[k]));
            let i = (q * 104729) % (n + 1);
            let want = pos.partition_point(|&p| p < i);
            assert_eq!(b.rank(i), Ok(want));
        }
    }
''', '''
    #[test]
    fn smoke() {
        let mut b = BitSet::new(10);
        b.set(3, true).unwrap();
        assert!(b.get(3));
        assert_eq!(b.count(), 1);
    }
'''))
