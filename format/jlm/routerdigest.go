package jlm

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
)

// routerSample is how many bytes of each router weight the digest reads.
const routerSample = 4096

// RouterDigest names the routing of the container's weights: a hash of the
// first bytes of every block's router and the geometry they sit in. Two
// checkpoints of one shape route differently, and an answer about which
// experts a model's routing uses (a saved use profile) is only the model's
// whose routers these are. It is "" for a dense model. The read is a few
// KiB a block, made once.
func (f *File) RouterDigest() (string, error) {
	f.routerOnce.Do(func() {
		h := sha256.New()
		any := false
		buf := make([]byte, routerSample)
		for _, e := range f.tab {
			if e.Role != RoleRouter {
				continue
			}
			any = true
			nq, _, _, err := spans(e.Type, e.Dims, e.NDim)
			if err != nil {
				f.routerErr = err
				return
			}
			b := buf[:min(uint64(len(buf)), nq)]
			if err := f.readAt(b, int64(e.QSOff)); err != nil {
				f.routerErr = fmt.Errorf("jlm: %s: router %d: %w", f.Path, e.Block, err)
				return
			}
			fmt.Fprintf(h, "%d:%d:%v:", e.Block, e.Type, e.Dims[:e.NDim])
			h.Write(b)
		}
		if any {
			f.routerID = hex.EncodeToString(h.Sum(nil)[:12])
		}
	})
	return f.routerID, f.routerErr
}
