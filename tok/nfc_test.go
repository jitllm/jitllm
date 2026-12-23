package tok

import "testing"

// TestNFCComposes pins the composition NFC needs on the cases that make it
// more than a table lookup: a decomposed accent, a singleton, Hangul jamo,
// marks out of combining-class order, and a mark blocked by another of its
// class. Each range is the source rune the output rune came from.
func TestNFCComposes(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"é", "é"},
		{"Å", "Å"},
		{"각", "각"},
		{"ậ", "ậ"},
		{"ậ", "ậ"},
		{"á́", "á́"},
		{"été", "été"},
		{"́e", "́e"},
	} {
		var n normText
		n.run(c.in, 0, nfcStages())
		if string(n.out) != c.want {
			t.Errorf("NFC(%+q) = %+q, want %+q", c.in, n.out, c.want)
		}
	}
	var n normText
	n.run("xéy", 10, nfcStages())
	want := [][2]int32{{10, 11}, {11, 12}, {11, 12}, {14, 15}}
	for i, w := range want {
		if n.start[i] != w[0] || n.end[i] != w[1] {
			t.Errorf("byte %d of %+q: range [%d, %d), want %v", i, n.out, n.start[i], n.end[i], w)
		}
	}
}
