package quant

import (
	"encoding/binary"
	"math/bits"
)

// The grid types, decoded as the reference's own decoders do: in f32, the
// scale d*(0.5+s)*0.25 (or its IQ3 and IQ1 forms) times an entry's value,
// signed. Every product is exact in f32 (a half times a five-bit odd
// integer and a power of two, times a value of six bits or an eighth), so
// both destinations agree.

// GridTable is the table a grid type's codes index: its entries, each width
// values a signed byte, in order. ok is false for any other type.
func GridTable(t Type) (entries string, width int, ok bool) {
	switch t {
	case IQ2_XXS:
		return iq2xxsGrid, 8, true
	case IQ2_XS:
		return iq2xsGrid, 8, true
	case IQ2_S:
		return iq2sGrid, 8, true
	case IQ3_XXS:
		return iq3xxsGrid, 4, true
	case IQ3_S:
		return iq3sGrid, 4, true
	case IQ1_S, IQ1_M:
		return iq1sGrid, 8, true
	}
	return "", 0, false
}

// signs7 is a seven-bit sign field with its eighth sign, the parity of the
// seven, above it.
func signs7(s uint32) uint8 {
	s &= 127
	return uint8(s) | uint8(bits.OnesCount32(s)&1)<<7
}

// signed is v negated where bit j of signs is set.
func signed(v float32, signs uint8, j int) float32 {
	if signs>>j&1 != 0 {
		return -v
	}
	return v
}

func dequantIQ2XXS[T destination](src []byte, dst []T, blocks uint64) {
	// block_iq2_xxs { f16 d; uint16 qs[32]; }: each 32 elements two words,
	// four grid indices, then four seven-bit sign fields and the scale.
	for b := uint64(0); b < blocks; b++ {
		blk := src[b*66:]
		d := float32(f16(binary.LittleEndian.Uint16(blk)))
		out := dst[b*qkK:]
		for ib := 0; ib < 8; ib++ {
			idx := blk[2+8*ib:]
			aux := binary.LittleEndian.Uint32(blk[6+8*ib:])
			db := d * (0.5 + float32(aux>>28)) * 0.25
			for l := 0; l < 4; l++ {
				sg := signs7(aux >> (7 * l))
				g := iq2xxsGrid[8*int(idx[l]):]
				for j := 0; j < 8; j++ {
					out[32*ib+8*l+j] = T(signed(db*float32(g[j]), sg, j))
				}
			}
		}
	}
}

func dequantIQ2XS[T destination](src []byte, dst []T, blocks uint64) {
	// block_iq2_xs { f16 d; uint16 qs[32]; uint8 scales[8]; }: a group's
	// nine-bit index and seven-bit signs in one half, a scale a nibble per
	// 16 elements.
	for b := uint64(0); b < blocks; b++ {
		blk := src[b*74:]
		d := float32(f16(binary.LittleEndian.Uint16(blk)))
		out := dst[b*qkK:]
		for ib := 0; ib < 8; ib++ {
			sc := blk[66+ib]
			db := [2]float32{d * (0.5 + float32(sc&0xf)) * 0.25, d * (0.5 + float32(sc>>4)) * 0.25}
			for l := 0; l < 4; l++ {
				q := binary.LittleEndian.Uint16(blk[2+2*(4*ib+l):])
				sg := signs7(uint32(q >> 9))
				g := iq2xsGrid[8*int(q&511):]
				for j := 0; j < 8; j++ {
					out[32*ib+8*l+j] = T(signed(db[l/2]*float32(g[j]), sg, j))
				}
			}
		}
	}
}

func dequantIQ2S[T destination](src []byte, dst []T, blocks uint64) {
	// block_iq2_s { f16 d; uint8 qs[64]; uint8 qh[8]; uint8 scales[8]; }:
	// qs the indices' low bytes then the eight-bit signs, qh the indices'
	// two high bits.
	for b := uint64(0); b < blocks; b++ {
		blk := src[b*82:]
		d := float32(f16(binary.LittleEndian.Uint16(blk)))
		out := dst[b*qkK:]
		for ib := 0; ib < 8; ib++ {
			sc := blk[74+ib]
			db := [2]float32{d * (0.5 + float32(sc&0xf)) * 0.25, d * (0.5 + float32(sc>>4)) * 0.25}
			for l := 0; l < 4; l++ {
				i := int(blk[2+4*ib+l]) | int(blk[66+ib])<<(8-2*l)&0x300
				sg := blk[34+4*ib+l]
				g := iq2sGrid[8*i:]
				for j := 0; j < 8; j++ {
					out[32*ib+8*l+j] = T(signed(db[l/2]*float32(g[j]), sg, j))
				}
			}
		}
	}
}

func dequantIQ3XXS[T destination](src []byte, dst []T, blocks uint64) {
	// block_iq3_xxs { f16 d; uint8 qs[96]; }: 64 indices of four-value
	// entries, then each 32 elements' word of four seven-bit sign fields
	// and the scale.
	for b := uint64(0); b < blocks; b++ {
		blk := src[b*98:]
		d := float32(f16(binary.LittleEndian.Uint16(blk)))
		out := dst[b*qkK:]
		for ib := 0; ib < 8; ib++ {
			aux := binary.LittleEndian.Uint32(blk[66+4*ib:])
			db := d * (0.5 + float32(aux>>28)) * 0.5
			for l := 0; l < 4; l++ {
				sg := signs7(aux >> (7 * l))
				g1, g2 := iq3xxsGrid[4*int(blk[2+8*ib+2*l]):], iq3xxsGrid[4*int(blk[3+8*ib+2*l]):]
				for j := 0; j < 4; j++ {
					out[32*ib+8*l+j] = T(signed(db*float32(g1[j]), sg, j))
					out[32*ib+8*l+j+4] = T(signed(db*float32(g2[j]), sg, j+4))
				}
			}
		}
	}
}

func dequantIQ3S[T destination](src []byte, dst []T, blocks uint64) {
	// block_iq3_s { f16 d; uint8 qs[64]; uint8 qh[8]; uint8 signs[32];
	// uint8 scales[4]; }: an index's ninth bit in qh, a scale a nibble per
	// 32 elements, d*(1+2s).
	for b := uint64(0); b < blocks; b++ {
		blk := src[b*110:]
		d := float32(f16(binary.LittleEndian.Uint16(blk)))
		out := dst[b*qkK:]
		for ib := 0; ib < 8; ib++ {
			db := d * float32(1+2*int(blk[106+ib/2]>>(4*(ib%2))&0xf))
			qh := int(blk[66+ib])
			for l := 0; l < 4; l++ {
				i1 := int(blk[2+8*ib+2*l]) | qh<<(8-2*l)&256
				i2 := int(blk[3+8*ib+2*l]) | qh<<(7-2*l)&256
				sg := blk[74+4*ib+l]
				g1, g2 := iq3sGrid[4*i1:], iq3sGrid[4*i2:]
				for j := 0; j < 4; j++ {
					out[32*ib+8*l+j] = T(signed(db*float32(g1[j]), sg, j))
					out[32*ib+8*l+j+4] = T(signed(db*float32(g2[j]), sg, j+4))
				}
			}
		}
	}
}

// iq1Delta is IQ1_S's and IQ1_M's shift of an entry's values, negative
// where its bit is set.
func iq1Delta(set bool) float32 {
	if set {
		return -0.125
	}
	return 0.125
}

func dequantIQ1S[T destination](src []byte, dst []T, blocks uint64) {
	// block_iq1_s { f16 d; uint8 qs[32]; uint16 qh[8]; }: an index's low
	// byte in qs, its three high bits, the scale and the delta's sign in
	// each 32 elements' qh.
	for b := uint64(0); b < blocks; b++ {
		blk := src[b*50:]
		d := float32(f16(binary.LittleEndian.Uint16(blk)))
		out := dst[b*qkK:]
		for ib := 0; ib < 8; ib++ {
			qh := binary.LittleEndian.Uint16(blk[34+2*ib:])
			dl := d * float32(2*int(qh>>12&7)+1)
			delta := iq1Delta(qh&0x8000 != 0)
			for l := 0; l < 4; l++ {
				g := iq1sGrid[8*(int(blk[2+4*ib+l])|int(qh>>(3*l)&7)<<8):]
				for j := 0; j < 8; j++ {
					out[32*ib+8*l+j] = T(dl * (float32(int8(g[j])) + delta))
				}
			}
		}
	}
}

func dequantIQ1M[T destination](src []byte, dst []T, blocks uint64) {
	// block_iq1_m { uint8 qs[32]; uint8 qh[16]; uint8 scales[8]; }: a
	// group's three high index bits and delta sign a nibble of qh, a
	// three-bit scale per 16 elements, and the f16 d the top nibbles of the
	// four scale words.
	for b := uint64(0); b < blocks; b++ {
		blk := src[b*56:]
		var sc [4]uint16
		for i := range sc {
			sc[i] = binary.LittleEndian.Uint16(blk[48+2*i:])
		}
		d := float32(f16(sc[0]>>12 | sc[1]>>8&0x00f0 | sc[2]>>4&0x0f00 | sc[3]&0xf000))
		out := dst[b*qkK:]
		for ib := 0; ib < 8; ib++ {
			s := sc[ib/2] >> (6 * (ib % 2))
			dl := [2]float32{d * float32(2*int(s&7)+1), d * float32(2*int(s>>3&7)+1)}
			for l := 0; l < 4; l++ {
				h := blk[32+2*ib+l/2] >> (4 * (l % 2))
				g := iq1sGrid[8*(int(blk[4*ib+l])|int(h&7)<<8):]
				delta := iq1Delta(h&8 != 0)
				for j := 0; j < 8; j++ {
					out[32*ib+8*l+j] = T(dl[l/2] * (float32(int8(g[j])) + delta))
				}
			}
		}
	}
}
