package rules

import "testing"

func TestCompile(t *testing.T) {
	if _, e := Compile("when neighbor_species == 1: energy += 0.1"); e != nil {
		t.Fatal(e)
	}
	if _, e := Compile("import os"); e == nil {
		t.Fatal("expected rejection")
	}
}
