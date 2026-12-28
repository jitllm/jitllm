package gguf

import (
	"fmt"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/quant"
)

// The GGUF ids of the two float block formats this reader decodes into a
// weight's parts (FP4Parts, FP8Parts). They are the file's numbers and stay
// in this package: the converter lays the parts out as the container's own
// rows.
const (
	// NVFP4 is a 64-element block: four unsigned E4M3 scales, one a 16, then
	// 32 bytes of E2M1 codes, element j of a 16 in byte j's low nibble and
	// element j+8 in its high.
	NVFP4 quant.Type = 40
	// F8E4M3 is one E4M3 byte an element, no scale.
	F8E4M3 quant.Type = 43
	// unstated is the id past the format's last that published files carry
	// (an "MXFP8" of a writer the format does not describe); it is refused by
	// name rather than as unknown.
	unstated quant.Type = 44
)

const (
	nvfp4Elems = 64
	nvfp4Bytes = 4 + 32
)

// FloatBlocks reports whether t is a float block format FP4Parts or
// FP8Parts decodes.
func FloatBlocks(t quant.Type) bool { return t == NVFP4 || t == F8E4M3 }

// sizeFloat sizes an NVFP4 or F8E4M3 tensor.
func sizeFloat(t *meta.Tensor) error {
	elems, err := elemsOf(t)
	if err != nil {
		return err
	}
	if t.Type == F8E4M3 {
		t.NBytes = elems
		return nil
	}
	if t.Dims[0]%nvfp4Elems != 0 {
		return fmt.Errorf("ne[0]=%d is not a multiple of NVFP4's %d-element blocks", t.Dims[0], nvfp4Elems)
	}
	t.NBytes = elems / nvfp4Elems * nvfp4Bytes
	return nil
}

// FP4Parts decodes n NVFP4 elements into the parts a checkpoint stores:
// codes two a byte, element 2j in the low nibble, and an E4M3 scale byte a
// 16. The format's scale is unsigned, its sign bit not read and 0x7F a
// zero; the byte is given as the E4M3 of the same value, so every weight
// decodes to what the format's reference decodes it to.
func FP4Parts(data []byte, n uint64) (codes, scales []byte, err error) {
	if n%nvfp4Elems != 0 || uint64(len(data)) != n/nvfp4Elems*nvfp4Bytes {
		return nil, nil, fmt.Errorf("%d NVFP4 elements in %d bytes", n, len(data))
	}
	codes, scales = make([]byte, n/2), make([]byte, n/16)
	for b := range n / nvfp4Elems {
		blk := data[b*nvfp4Bytes:]
		for s := range uint64(4) {
			sc := blk[s] & 0x7F
			if sc == 0x7F {
				sc = 0
			}
			scales[b*4+s] = sc
			qs := blk[4+s*8:]
			out := codes[(b*4+s)*8:]
			for j := range 4 {
				lo, hi := qs[2*j], qs[2*j+1]
				out[j] = lo&15 | hi<<4
				out[j+4] = lo>>4 | hi&0xF0
			}
		}
	}
	return codes, scales, nil
}

// FP8Parts is n F8E4M3 elements as the parts a checkpoint stores: the
// values, and the E8M0 exponent of 2^0 a 32, the format having no scale.
func FP8Parts(data []byte, n uint64) (vals, scales []byte, err error) {
	if n%32 != 0 || uint64(len(data)) != n {
		return nil, nil, fmt.Errorf("%d F8_E4M3 elements in %d bytes, or not whole 32-wide blocks", n, len(data))
	}
	scales = make([]byte, n/32)
	for i := range scales {
		scales[i] = 127
	}
	return data, scales, nil
}

// elemsOf is a tensor's element count, its shape checked.
func elemsOf(t *meta.Tensor) (uint64, error) {
	if len(t.Dims) == 0 {
		return 0, fmt.Errorf("tensor has no dimensions")
	}
	elems := uint64(1)
	for i, d := range t.Dims {
		if d == 0 {
			return 0, fmt.Errorf("dimension %d is zero", i)
		}
		if elems > ^uint64(0)/d {
			return 0, fmt.Errorf("shape %v overflows", t.Dims)
		}
		elems *= d
	}
	return elems, nil
}
