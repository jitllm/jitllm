package kcache

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func testName(c *Cache, i int) Name { return c.Name("a device", []uint64{uint64(i)}) }

// TestEntriesReadBackWhole: an entry reads back as it was put; one cut
// short, with a byte changed, with another entry's bytes under its name, or
// of another magic is refused, removed and counted, and a missing one is a
// miss. Another build's or device's name, or other words, is another entry.
func TestEntriesReadBackWhole(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir, WithBuild("a build"))
	if err != nil {
		t.Fatal(err)
	}
	payload := bytes.Repeat([]byte("codes "), 1000)
	n := testName(c, 1)
	if err := c.Put(n, payload); err != nil {
		t.Fatal(err)
	}
	if got, ok := c.Get(n); !ok || !bytes.Equal(got, payload) {
		t.Fatalf("an entry read back %d bytes (found %v), put %d", len(got), ok, len(payload))
	}
	other, err := Open(dir, WithBuild("another build"))
	if err != nil {
		t.Fatal(err)
	}
	if other.Name("a device", []uint64{1}) == n || c.Name("another device", []uint64{1}) == n || testName(c, 2) == n {
		t.Fatal("another build, device or words names the same entry")
	}
	if _, ok := other.Get(other.Name("a device", []uint64{1})); ok {
		t.Fatal("another build read the entry")
	}
	spoil := map[string]func([]byte) []byte{
		"cut short":       func(b []byte) []byte { return b[:len(b)-7] },
		"a byte changed":  func(b []byte) []byte { b[len(b)-100] ^= 1; return b },
		"its length long": func(b []byte) []byte { return append(b, 0) },
		"another magic":   func(b []byte) []byte { b[0] ^= 1; return b },
		"another entry's": func(b []byte) []byte {
			m := testName(c, 3)
			if err := c.Put(m, payload); err != nil {
				t.Fatal(err)
			}
			o, err := os.ReadFile(c.path(m))
			if err != nil {
				t.Fatal(err)
			}
			return o
		},
		"nothing": func([]byte) []byte { return nil },
	}
	for what, f := range spoil {
		if err := c.Put(n, payload); err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(c.path(n))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(c.path(n), f(b), 0o644); err != nil {
			t.Fatal(err)
		}
		before := c.Stats().Refused
		if _, ok := c.Get(n); ok {
			t.Fatalf("an entry %s was read", what)
		}
		if c.Stats().Refused != before+1 {
			t.Fatalf("an entry %s was not counted refused", what)
		}
		if _, err := os.Stat(c.path(n)); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("an entry %s was left in place: %v", what, err)
		}
	}
	before := c.Stats().Misses
	if _, ok := c.Get(testName(c, 9)); ok || c.Stats().Misses != before+1 {
		t.Fatal("a missing entry was not a miss")
	}
}

// TestAnUnstampedBuildKeepsNothing: a build that names no revision opens no
// cache.
func TestAnUnstampedBuildKeepsNothing(t *testing.T) {
	if _, err := Open(t.TempDir(), WithBuild("")); !errors.Is(err, ErrUnstamped) {
		t.Fatalf("an empty build opened a cache: %v", err)
	}
	// A test binary states no revision.
	if b := Build(); b != "" {
		t.Fatalf("the test binary names a build: %q", b)
	}
	if _, err := Open(t.TempDir()); !errors.Is(err, ErrUnstamped) {
		t.Fatalf("the test binary opened a cache under its own build: %v", err)
	}
}

// TestTheEntriesReadLongestAgoGoFirst: past its limit, the cache removes the
// entries read longest ago first, down to three quarters of it; one read
// since it was written stays.
func TestTheEntriesReadLongestAgoGoFirst(t *testing.T) {
	dir := t.TempDir()
	const each = 1000
	entry := int64(header + each)
	c, err := Open(dir, WithBuild("a build"), WithLimit(8*entry))
	if err != nil {
		t.Fatal(err)
	}
	payload := bytes.Repeat([]byte{7}, each)
	at := time.Now().Add(-time.Hour)
	for i := range 8 {
		if err := c.Put(testName(c, i), payload); err != nil {
			t.Fatal(err)
		}
		at = at.Add(time.Minute)
		if err := os.Chtimes(c.path(testName(c, i)), at, at); err != nil {
			t.Fatal(err)
		}
	}
	// Entry 0 read now: the most recent.
	if _, ok := c.Get(testName(c, 0)); !ok {
		t.Fatal("entry 0 is not there")
	}
	if err := c.Put(testName(c, 8), payload); err != nil {
		t.Fatal(err)
	}
	var kept []int
	for i := range 9 {
		if _, err := os.Stat(c.path(testName(c, i))); err == nil {
			kept = append(kept, i)
		}
	}
	want := []int{0, 4, 5, 6, 7, 8}
	if fmt.Sprint(kept) != fmt.Sprint(want) {
		t.Fatalf("kept %v past the limit, want %v (the 6 entries limit*3/4 holds, those read longest ago gone)", kept, want)
	}
	if c.Stats().Evicted != 3 {
		t.Fatalf("%d evicted, want 3", c.Stats().Evicted)
	}
}

// TestWritesAreWhole: readers beside writers of one name see a whole entry
// or none, never part of one, and a writer's temporary file left behind is
// removed once it is stale.
func TestWritesAreWhole(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir, WithBuild("a build"))
	if err != nil {
		t.Fatal(err)
	}
	n := testName(c, 1)
	payloads := [][]byte{bytes.Repeat([]byte{1}, 1<<20), bytes.Repeat([]byte{2}, 1<<19)}
	// Windows refuses to replace a file a reader holds open, and four
	// readers in a loop on one entry hold it nearly always: there a write
	// may go unkept, which composes the form again, and only what a reader
	// sees is held.
	if err := c.Put(n, payloads[0]); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	var unkept atomic.Int64
	for w := range 4 {
		wg.Go(func() {
			for i := range 50 {
				if err := c.Put(n, payloads[(w+i)%2]); err != nil {
					if runtime.GOOS == "windows" {
						unkept.Add(1)
						continue
					}
					t.Error(err)
					return
				}
			}
		})
	}
	for range 4 {
		wg.Go(func() {
			for range 200 {
				got, ok := c.Get(n)
				if ok && !bytes.Equal(got, payloads[0]) && !bytes.Equal(got, payloads[1]) {
					t.Error("a reader saw part of an entry")
					return
				}
			}
		})
	}
	wg.Wait()
	st := c.Stats()
	t.Logf("%d written, %d unkept, %+v", st.Written, unkept.Load(), st)
	if st.Refused != 0 {
		t.Fatalf("%d entries refused while written: a reader saw one not whole", st.Refused)
	}
	if st.Written == 0 || st.Hits == 0 {
		t.Fatalf("nothing written or read back: %+v", st)
	}
	stale := filepath.Join(dir, tmpPrefix+"left")
	if err := os.WriteFile(stale, []byte("part"), 0o644); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-2 * staleTemp)
	if err := os.Chtimes(stale, old, old); err != nil {
		t.Fatal(err)
	}
	c.mu.Lock()
	c.scan(false)
	c.mu.Unlock()
	if _, err := os.Stat(stale); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a stale temporary file stayed: %v", err)
	}
}

// kept is a value of the shape a form's codes take: nested slices, a
// pointer, bytes.
type kept struct {
	Name  string
	Words []uint64
	Text  []byte
	Inner *keptInner
}

type keptInner struct {
	Rows []int32
}

// TestValuesReadBackAsTheyAre: Keep keeps a value Load reads back equal; a
// value the encoding would change is not kept; what does not decode into
// the value asked is refused and removed, and so is a payload that is no
// encoding at all.
func TestValuesReadBackAsTheyAre(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir, WithBuild("a build"))
	if err != nil {
		t.Fatal(err)
	}
	v := []kept{{Name: "a", Words: []uint64{1, 2, 3}, Text: []byte{0xc3}, Inner: &keptInner{Rows: []int32{-1, 7}}}, {Name: "b"}}
	n := c.Name("a device", []uint64{1})
	if err := c.Keep(n, v); err != nil {
		t.Fatal(err)
	}
	var back []kept
	if !c.Load(n, &back) || !reflect.DeepEqual(back, v) {
		t.Fatalf("read back %+v, kept %+v", back, v)
	}

	changed := c.Name("a device", []uint64{2})
	if err := c.Keep(changed, []kept{{Name: "c", Words: []uint64{}}}); !errors.Is(err, ErrChanged) {
		t.Fatalf("an empty slice, which reads back nil, kept: %v", err)
	}
	if c.Load(changed, &back) {
		t.Fatal("a value not kept read back")
	}

	other := c.Name("a device", []uint64{3})
	if err := c.Keep(other, "a string"); err != nil {
		t.Fatal(err)
	}
	if c.Load(other, &back) {
		t.Fatal("a string read back as forms")
	}
	if _, err := os.Stat(c.path(other)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("an entry that did not decode was left in place: %v", err)
	}

	junk := c.Name("a device", []uint64{4})
	if err := c.Put(junk, []byte("no encoding")); err != nil {
		t.Fatal(err)
	}
	if c.Load(junk, &back) {
		t.Fatal("a payload that is no encoding read back")
	}
	if st := c.Stats(); st.Hits != 1 || st.Refused != 2 || st.Misses != 1 {
		t.Fatalf("one read back, two refused, one missed: %+v", st)
	}
}

// TestADirectoryOthersMayWriteKeepsNothing: a directory any user may write
// is refused, since its entries would be code this process runs; the same
// directory kept to its owner is opened.
func TestADirectoryOthersMayWriteKeepsNothing(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a Windows directory's writers are its access list's, not its mode's")
	}
	dir := t.TempDir()
	if err := os.Chmod(dir, 0o777); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir, WithBuild("a build")); !errors.Is(err, ErrShared) {
		t.Fatalf("a directory others may write opened: %v", err)
	}
	if err := os.Chmod(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir, WithBuild("a build")); err != nil {
		t.Fatalf("the user's own directory: %v", err)
	}
}
