package composer

import "github.com/jitllm/jitllm/composer/ir"

// ByteSums makes a byte dot's operand that adds two words byte by byte
// without carries, as the low seven bits' sum and the top bits' xor
// (Xor(Add(a&0x7f.., b&0x7f..), (a^b)&0x80..)), one byte add (OpAddBytes):
// the lanes' byte add where the idiom took six operations and two
// constants. A byte dot runs only in vector lanes, so its operands do too.
type ByteSums struct{}

func (ByteSums) Name() string { return "bytesums" }

func (p ByteSums) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (ByteSums) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	var m *Kernel
	for i, n := 0, len(k.Nodes); i < n; i++ {
		if op := k.Nodes[i].Op; op != OpDot4 && op != OpDot4U {
			continue
		}
		for _, slot := range [2]bool{false, true} {
			x := k.Nodes[i].A
			if slot {
				x = k.Nodes[i].B
			}
			a, b, ok := k.byteSum(x)
			if !ok {
				continue
			}
			if m == nil {
				m = k.clone()
			}
			s := m.bin(OpAddBytes, ir.U32, a, b)
			if slot {
				m.Nodes[i].B = s
			} else {
				m.Nodes[i].A = s
			}
		}
	}
	if m == nil {
		return nil, false, nil
	}
	return []*Kernel{m}, true, nil
}

// byteSum reports whether node x is a and b added byte by byte without
// carries: the sum of their low seven bits a byte, xor the top bit of each
// byte of a xor b.
func (k *Kernel) byteSum(x int) (a, b int, ok bool) {
	nd := k.Nodes[x]
	if nd.Op != OpXor || nd.Type != ir.U32 {
		return 0, 0, false
	}
	for _, st := range [2][2]int{{nd.A, nd.B}, {nd.B, nd.A}} {
		a, b, ok := k.lowSums(st[0])
		if !ok {
			continue
		}
		c, d, ok := k.topXor(st[1])
		if ok && (a == c && b == d || a == d && b == c) {
			return a, b, true
		}
	}
	return 0, 0, false
}
