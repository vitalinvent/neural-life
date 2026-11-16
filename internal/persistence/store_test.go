package persistence

import (
	"encoding/json"
	"path/filepath"
	"testing"
)

func TestSQLiteCRUD(t *testing.T) {
	s, e := Open(filepath.Join(t.TempDir(), "x.sqlite"))
	if e != nil {
		t.Fatal(e)
	}
	defer s.Close()
	cfg := json.RawMessage(`{"width":16,"height":16}`)
	x, e := s.SaveConfig(ConfigRecord{Name: "test", Config: cfg})
	if e != nil {
		t.Fatal(e)
	}
	xs, e := s.ListConfigs()
	if e != nil || len(xs) != 1 {
		t.Fatalf("list configs: %v %d", e, len(xs))
	}
	var v map[string]int
	if e = json.Unmarshal(xs[0].Config, &v); e != nil || v["width"] != 16 {
		t.Fatalf("bad config json %s %v", xs[0].Config, e)
	}
	r, e := s.SaveRule(RuleRecord{Name: "rule", Code: "when neighbor_alive: energy += 0.1", Version: 1})
	if e != nil {
		t.Fatal(e)
	}
	rs, e := s.ListRules()
	if e != nil || len(rs) != 1 || rs[0].ID != r.ID {
		t.Fatalf("list rules: %v", e)
	}
	if e = s.DeleteConfig(x.ID); e != nil {
		t.Fatal(e)
	}
	if e = s.DeleteRule(r.ID); e != nil {
		t.Fatal(e)
	}
}
