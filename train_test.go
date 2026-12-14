// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestPrepareBook(t *testing.T) {
	in := "pre\r\n*** START OF THE PROJECT GUTENBERG EBOOK X\r\nHello.\r\n*** END OF THE PROJECT GUTENBERG EBOOK X\r\nlicense"
	if got := prepareBook(in); got != "Hello." {
		t.Fatalf("%q", got)
	}
}

func TestReadGutenbergTakesFirstBooks(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "txt-files.tar.zip")
	var tarBuf bytes.Buffer
	tw := tar.NewWriter(&tarBuf)
	add := func(name, body string, dir bool) {
		t.Helper()
		b := []byte(body)
		hdr := &tar.Header{Name: name, Mode: 0o644, Size: int64(len(b))}
		if dir {
			hdr.Typeflag = tar.TypeDir
			hdr.Mode = 0o755
			hdr.Size = 0
			b = nil
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(b); err != nil {
			t.Fatal(err)
		}
	}
	add("cache/epub/1/notes.dat", "skip me", false)
	add("cache/epub/1/pg1.txt", "HEADER\n*** START OF THE PROJECT GUTENBERG EBOOK X\nAlpha.\n*** END OF THE PROJECT GUTENBERG EBOOK X\nlicense", false)
	add("cache/epub/2/", "", true)
	add("cache/epub/2/pg2.txt", "Beta.", false)
	add("cache/epub/3/pg3.txt", "Gamma.", false)
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	w, err := zw.Create("txt-files.tar")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(tarBuf.Bytes()); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	got, err := readGutenberg(path, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got != "Alpha.\nBeta." {
		t.Fatalf("readGutenberg = %q", got)
	}
	if _, err := readGutenberg(path, 4); err == nil {
		t.Fatal("expected an error when fewer than 4 books are present")
	}
}
