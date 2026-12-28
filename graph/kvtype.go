package graph

// KVType is the KV cache's element format, which every attention kernel
// bakes: it decides how a kernel widens what it reads and how far apart two
// elements and two positions are in bytes. It is forced per model with
// WithKVType (or SetKVType). Unforced, the cache is the device's default,
// f32 where a selection reads the history, and a quantized cache is never
// chosen for the caller: it changes the answer.
//
//	KVF32   4 bytes an element
//	KVF16   binary16, 2 bytes an element
//	KVBF16  bfloat16, 2 bytes an element, rounded to nearest even
//	KVQ8_0  q8_0 per head row: a row of hd elements is nb = ceil(hd/32)
//	        blocks, stored as nb*32 int8 (the last block zero-padded)
//	        followed by nb pairs {d, s} of float32; element e is d[e/32] * q[e]
//	KVQ4_0, KVQ4_1, KVQ5_0, KVQ5_1, KVIQ4_NL  GGUF blocks of those formats
//	        per head row (BlockFmt): a row of hd elements is ceil(hd/32)
//	        blocks in the type's layout, the last zero-padded, quantized as
//	        the type's reference quantizer does and rounded up to a float32
//	        slot
//
// A q8 row is laid out as the activation quantizer writes it (the int8 run,
// then one pair a block), so the append is that generated kernel and nothing
// else, and its rounding is the Q8_0 reference quantizer's (amax/127, round
// half away from zero). The pair's second float is the quantizer's block-sum
// term, which no attention kernel reads: the row costs 40 bytes a block where
// a GGUF Q8_0 block costs 34. A store kernel writing the scale alone (36) or
// as binary16 (34) is the upgrade.
//
// A q8 history's row is its heads' q8 rows (composer.Pool.Q8): the append
// quantizes each head's row whole, and every read widens its element. MLA's
// one latent row is a head row whose value is read as its prefix, and an
// indexer's key as a span of the row. A forced q8 cache rounds an indexer's
// key too, so its selection is the rounded key's: the caller's choice. A
// block history's row is its heads' rows of blocks (composer.Pool.Block),
// held as a q8 history's are. A q8 or block row is the quantization unit, so
// such a cache is addressed in whole rows: kvStride must be a multiple of hd,
// and a kernel's hd is the row's width (an MLA value that is a prefix of a
// wider row is not expressible, and its cache is refused at the model).
type KVType uint8

const (
	KVF32 KVType = iota
	KVF16
	KVQ8_0
	KVQ4_0
	KVQ4_1
	KVQ5_0
	KVQ5_1
	KVIQ4_NL
	KVBF16
)

// KVFormats is how many KV formats there are, what a table by format holds.
const KVFormats = int(KVBF16) + 1

// KVQ8Block is the elements one q8 scale covers.
const KVQ8Block = 32

func (t KVType) String() string {
	switch t {
	case KVF16:
		return "f16"
	case KVQ8_0:
		return "q8_0"
	case KVQ4_0:
		return "q4_0"
	case KVQ4_1:
		return "q4_1"
	case KVQ5_0:
		return "q5_0"
	case KVQ5_1:
		return "q5_1"
	case KVIQ4_NL:
		return "iq4_nl"
	case KVBF16:
		return "bf16"
	}
	return "f32"
}

// Halves is whether t holds each element in half a word: binary16 or
// bfloat16, converted in rows of any width.
func (t KVType) Halves() bool { return t == KVF16 || t == KVBF16 }

// Block is t's GGUF block format, 0 for one that is not blocks.
func (t KVType) Block() BlockFmt {
	switch t {
	case KVQ4_0:
		return BlockQ4_0
	case KVQ4_1:
		return BlockQ4_1
	case KVQ5_0:
		return BlockQ5_0
	case KVQ5_1:
		return BlockQ5_1
	case KVIQ4_NL:
		return BlockIQ4NL
	}
	return 0
}

// Quantized is whether t holds head rows quantized whole: q8 rows or blocks.
func (t KVType) Quantized() bool { return t == KVQ8_0 || t.Block() != 0 }

// KVRowBytes is the bytes one head row of hd elements occupies in format t.
// Every format's row is a multiple of four bytes for the hd the caches use
// (f16 needs hd even), so a row starts on a float32 slot.
func KVRowBytes(t KVType, hd int) int {
	switch t {
	case KVF16, KVBF16:
		return 2 * hd
	case KVQ8_0:
		nb := (hd + KVQ8Block - 1) / KVQ8Block
		return nb * (KVQ8Block + 8)
	}
	if b := t.Block(); b != 0 {
		return 4 * BlockRowWords(b, hd)
	}
	return 4 * hd
}
