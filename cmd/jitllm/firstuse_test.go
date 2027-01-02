package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/localserver"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// firstUseFolder is a models folder holding stories260K.gguf and nothing
// else, set as this test's JITLLM_MODELS.
func firstUseFolder(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile(testmodels.Path("stories260K.gguf"))
	if err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS) -- this gate would prove nothing", err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "stories260K.gguf"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("JITLLM_MODELS", dir)
	return dir
}

const firstUseNote = "is not converted yet"

// TestRunConvertsANameOnFirstUse: `jitllm run NAME` with only NAME.gguf in
// the models folder converts it there, once, and runs it; the second run
// opens the container the first wrote and converts nothing.
func TestRunConvertsANameOnFirstUse(t *testing.T) {
	dir := firstUseFolder(t)
	none := "127.0.0.1:1"
	run := func() (string, string) {
		out, errOut, err := capture(t, func() error {
			return runCmd([]string{"-addr", none, "-n", "4", "stories260K", "Once upon a time"})
		})
		if err != nil {
			t.Fatalf("jitllm run stories260K: %v\n%s", err, errOut)
		}
		return out, errOut
	}
	out1, err1 := run()
	dst := filepath.Join(dir, "stories260K.jlm")
	fi1, err := os.Stat(dst)
	if err != nil {
		t.Fatalf("the first run wrote no container: %v\n%s", err, err1)
	}
	if n := strings.Count(err1, firstUseNote); n != 1 {
		t.Fatalf("the first run converted %d times:\n%s", n, err1)
	}
	if !strings.Contains(err1, "convert  "+filepath.Join(dir, "stories260K.gguf")+" -> "+dst) {
		t.Errorf("the conversion did not say what it converts:\n%s", err1)
	}
	out2, err2 := run()
	if n := strings.Count(err2, firstUseNote); n != 0 {
		t.Fatalf("the second run converted again:\n%s", err2)
	}
	fi2, err := os.Stat(dst)
	if err != nil || !fi2.ModTime().Equal(fi1.ModTime()) || !os.SameFile(fi1, fi2) {
		t.Fatalf("the second run rewrote the container: %v", err)
	}
	if strings.TrimSpace(out1) == "" || out1 != out2 {
		t.Fatalf("the two runs answered %q and %q", out1, out2)
	}
}

// TestRunConvertsANameBeforeTheService: with a service answering, the name
// is converted into the models folder the service reads before the service
// is asked for it, once.
func TestRunConvertsANameBeforeTheService(t *testing.T) {
	dir := firstUseFolder(t)
	var got map[string]any
	s := fakeService(t, localserver.APIVersion, &got)
	for i, want := range []int{1, 0} {
		var note bytes.Buffer
		var svc *localserver.Info
		_, errOut, err := capture(t, func() error {
			var err error
			svc, _, err = runTarget(context.Background(), "stories260K", s.URL, "", false, nil, &note)
			return err
		})
		if err != nil || svc == nil {
			t.Fatalf("run %d: runTarget: %v %v\n%s", i, svc, err, errOut)
		}
		if n := strings.Count(note.String(), firstUseNote); n != want {
			t.Fatalf("run %d converted %d times, want %d:\n%s", i, n, want, note.String())
		}
	}
	if p, _, err := localserver.Find([]string{dir}, "stories260K"); err != nil || p != filepath.Join(dir, "stories260K.jlm") {
		t.Fatalf("the service's folder holds no container by the name: %q %v", p, err)
	}
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	var out bytes.Buffer
	if err := newRemoteRun(s.URL, "", "stories260K", 4, "", fs, samplingFlags{}).once(false, "hi", &out); err != nil ||
		got["model"] != "stories260K" {
		t.Fatalf("the service was asked %v: %v", got["model"], err)
	}
}

// setVersion writes v into the container's version word.
func setVersion(t *testing.T, path string, v uint32) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	if _, err := f.WriteAt(b[:], 8); err != nil {
		t.Fatal(err)
	}
}

// olderText clears the two words where an older header states the blocks a
// picture runs (jlm.TakesPictures reads them below version 40), as a text
// container of that version holds them; this version keeps other fields
// there.
func olderText(t *testing.T, path string) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	for _, at := range [][2]int64{{128, 8}, {152, 4}} {
		if _, err := f.WriteAt(make([]byte, at[1]), at[0]); err != nil {
			t.Fatal(err)
		}
	}
	if images, known, err := jlm.TakesPictures(path); err != nil || !known || images {
		t.Fatalf("the older header reads as taking pictures %v (known %v, %v)", images, known, err)
	}
}

// TestRunRemakesAnOlderContainer: a container of an older version, beside the
// source it was made from, is CONVERTED AGAIN and runs. Nothing is migrated:
// a version this build does not read is converted again from its source.
func TestRunRemakesAnOlderContainer(t *testing.T) {
	dir := firstUseFolder(t)
	dst := filepath.Join(dir, "stories260K.jlm")
	if _, _, err := capture(t, func() error { return convertCmd([]string{filepath.Join(dir, "stories260K.gguf"), dst}) }); err != nil {
		t.Fatal(err)
	}
	// Any older word will do: what reaches this build is the source, so the
	// gate does not depend on which version it stood at.
	old := uint32(jlm.Version - 1)
	setVersion(t, dst, old)
	olderText(t, dst)
	if _, err := jlm.Open(dst); err == nil {
		t.Fatal("the container under the older word still opens: the gate tests nothing")
	}
	var note bytes.Buffer
	if _, _, err := capture(t, func() error {
		_, _, err := runTarget(context.Background(), "stories260K", "127.0.0.1:1", "", false, nil, &note)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if v, err := jlm.ReadVersion(dst); err != nil || v != jlm.Version {
		t.Fatalf("version %d after the run (%v):\n%s", v, err, note.String())
	}
	if !strings.Contains(note.String(), "converting it again") {
		t.Fatalf("the note does not say it converted the container again:\n%s", note.String())
	}
	if _, _, err := capture(t, func() error {
		return runCmd([]string{"-addr", "127.0.0.1:1", "-n", "4", "stories260K", "Once"})
	}); err != nil {
		t.Fatalf("the container made again does not run: %v", err)
	}
}

// TestRunReconvertsAnAncientContainer: a container of a version this build
// does not read is converted again from the GGUF beside it; one that reads
// pictures with no mmproj beside it is refused, naming the command, rather
// than rebuilt text-only.
func TestRunReconvertsAnAncientContainer(t *testing.T) {
	dir := firstUseFolder(t)
	dst := filepath.Join(dir, "stories260K.jlm")
	const ancient = 20
	header := func(nVis uint32) {
		b := make([]byte, jlm.HeaderBytes)
		copy(b, jlm.Magic)
		binary.LittleEndian.PutUint32(b[8:], ancient)
		binary.LittleEndian.PutUint32(b[152:], nVis)
		if err := os.WriteFile(dst, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	target := func() (string, error) {
		var note bytes.Buffer
		_, errOut, err := capture(t, func() error {
			_, _, err := runTarget(context.Background(), "stories260K", "127.0.0.1:1", "", false, nil, &note)
			return err
		})
		return note.String() + errOut, err
	}

	header(1)
	if out, err := target(); err == nil || !strings.Contains(err.Error(), "mmproj") {
		t.Fatalf("a container that takes pictures was not refused: %v\n%s", err, out)
	}
	if v, _ := jlm.ReadVersion(dst); v != ancient {
		t.Fatalf("the refused container was rewritten to version %d", v)
	}

	header(0)
	out, err := target()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if v, err := jlm.ReadVersion(dst); err != nil || v != jlm.Version || !strings.Contains(out, "converting it again") {
		t.Fatalf("version %d after the run (%v):\n%s", v, err, out)
	}
	if _, _, err := capture(t, func() error {
		return runCmd([]string{"-addr", "127.0.0.1:1", "-n", "4", "stories260K", "Once"})
	}); err != nil {
		t.Fatalf("the reconverted container does not run: %v", err)
	}
}

// TestConversionReportsItsWrite: the conversion's report follows the part
// the writer grows, by its bytes on the disk against its size.
func TestConversionReportsItsWrite(t *testing.T) {
	const total = 4 << 20
	dst := filepath.Join(t.TempDir(), "m.jlm")
	quit := make(chan struct{})
	var before bytes.Buffer
	go func() {
		time.Sleep(60 * time.Millisecond)
		close(quit)
	}()
	reportWrite(&before, dst, 10*time.Millisecond, quit)
	if !strings.Contains(before.String(), "reading the source") || strings.Contains(before.String(), "write ") {
		t.Fatalf("before the part: %q", before.String())
	}
	f, err := os.Create(jlm.PartPath(dst))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(total); err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteAt(bytes.Repeat([]byte{1}, total/4), 0); err != nil {
		t.Fatal(err)
	}
	f.Close()
	if n, _, ok := jlm.Written(dst); !ok || n >= total {
		t.Skipf("the filesystem allocated the presized part in full, so written bytes cannot be told from its size here")
	}
	quit = make(chan struct{})
	var during bytes.Buffer
	go func() {
		time.Sleep(60 * time.Millisecond)
		close(quit)
	}()
	reportWrite(&during, dst, 10*time.Millisecond, quit)
	if !strings.Contains(during.String(), "write    0.00 of 0.00 GiB (25%)") {
		t.Fatalf("a quarter written: %q", during.String())
	}
}
