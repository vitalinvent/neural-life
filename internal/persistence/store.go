// Package persistence uses Python's standard-library sqlite3 driver. SQLite is
// touched only by configuration/rule CRUD, never by the simulation hot loop.
package persistence

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os/exec"
	"time"
)

type Store struct{ Path string }
type ConfigRecord struct {
	ID           int64           `json:"id"`
	Name         string          `json:"name"`
	Description  string          `json:"description"`
	Config       json.RawMessage `json:"config"`
	ActiveRuleID *int64          `json:"activeRuleId,omitempty"`
	UpdatedAt    time.Time       `json:"updatedAt"`
}
type RuleRecord struct {
	ID          int64     `json:"id"`
	Name        string    `json:"name"`
	Description string    `json:"description"`
	Code        string    `json:"code"`
	Version     int       `json:"version"`
	UpdatedAt   time.Time `json:"updatedAt"`
}

const bridge = `import sqlite3,json,sys,datetime,os
p=sys.argv[1]; req=json.load(sys.stdin); c=sqlite3.connect(p); c.row_factory=sqlite3.Row
c.executescript('''PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000; CREATE TABLE IF NOT EXISTS configs(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL UNIQUE,description TEXT NOT NULL DEFAULT '',config_json TEXT NOT NULL,active_rule_id INTEGER,created_at TEXT NOT NULL,updated_at TEXT NOT NULL); CREATE TABLE IF NOT EXISTS rules(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL UNIQUE,description TEXT NOT NULL DEFAULT '',code TEXT NOT NULL,version INTEGER NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL);''')
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
def rows(q): return [dict(x) for x in c.execute(q)]
a=req['action']; result=None
if a=='configs':
 result=rows('SELECT id,name,description,config_json AS config,active_rule_id AS activeRuleId,updated_at AS updatedAt FROM configs ORDER BY name')
 for x in result: x['config']=json.loads(x['config'])
elif a=='save_config':
 x=req['item']; rid=x.get('activeRuleId'); raw=json.dumps(x['config'],separators=(',',':'))
 if x.get('id'): c.execute('UPDATE configs SET name=?,description=?,config_json=?,active_rule_id=?,updated_at=? WHERE id=?',(x['name'],x.get('description',''),raw,rid,now,x['id'])); ident=x['id']
 else: cur=c.execute('INSERT INTO configs(name,description,config_json,active_rule_id,created_at,updated_at) VALUES(?,?,?,?,?,?)',(x['name'],x.get('description',''),raw,rid,now,now)); ident=cur.lastrowid
 c.commit(); result=dict(c.execute('SELECT id,name,description,config_json AS config,active_rule_id AS activeRuleId,updated_at AS updatedAt FROM configs WHERE id=?',(ident,)).fetchone()); result['config']=json.loads(result['config'])
elif a=='delete_config': c.execute('DELETE FROM configs WHERE id=?',(req['id'],)); c.commit(); result={'ok':True}
elif a=='rules': result=rows('SELECT id,name,description,code,version,updated_at AS updatedAt FROM rules ORDER BY name')
elif a=='save_rule':
 x=req['item']; v=x.get('version') or 1
 if x.get('id'): c.execute('UPDATE rules SET name=?,description=?,code=?,version=?,updated_at=? WHERE id=?',(x['name'],x.get('description',''),x['code'],v,now,x['id'])); ident=x['id']
 else: cur=c.execute('INSERT INTO rules(name,description,code,version,created_at,updated_at) VALUES(?,?,?,?,?,?)',(x['name'],x.get('description',''),x['code'],v,now,now)); ident=cur.lastrowid
 c.commit(); result=dict(c.execute('SELECT id,name,description,code,version,updated_at AS updatedAt FROM rules WHERE id=?',(ident,)).fetchone())
elif a=='delete_rule': c.execute('DELETE FROM rules WHERE id=?',(req['id'],)); c.commit(); result={'ok':True}
print(json.dumps(result))
`

func (s *Store) call(action string, item any, id int64, out any) error {
	req := map[string]any{"action": action}
	if item != nil {
		req["item"] = item
	}
	if id != 0 {
		req["id"] = id
	}
	b, _ := json.Marshal(req)
	cmd := exec.Command("python3", "-c", bridge, s.Path)
	cmd.Stdin = bytes.NewReader(b)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if e := cmd.Run(); e != nil {
		return fmt.Errorf("sqlite bridge: %w: %s", e, stderr.String())
	}
	if out != nil {
		if e := json.Unmarshal(stdout.Bytes(), out); e != nil {
			return e
		}
	}
	return nil
}
func Open(path string) (*Store, error) {
	s := &Store{Path: path}
	var v any
	if e := s.call("configs", nil, 0, &v); e != nil {
		return nil, e
	}
	return s, nil
}
func (s *Store) Close() error { return nil }
func (s *Store) ListConfigs() ([]ConfigRecord, error) {
	var raw []struct {
		ID           int64           `json:"id"`
		Name         string          `json:"name"`
		Description  string          `json:"description"`
		Config       json.RawMessage `json:"config"`
		ActiveRuleID *int64          `json:"activeRuleId"`
		UpdatedAt    string          `json:"updatedAt"`
	}
	e := s.call("configs", nil, 0, &raw)
	out := make([]ConfigRecord, 0, len(raw))
	for _, x := range raw {
		t, _ := time.Parse(time.RFC3339Nano, x.UpdatedAt)
		out = append(out, ConfigRecord{x.ID, x.Name, x.Description, x.Config, x.ActiveRuleID, t})
	}
	return out, e
}
func (s *Store) SaveConfig(x ConfigRecord) (ConfigRecord, error) {
	item := map[string]any{"id": x.ID, "name": x.Name, "description": x.Description, "config": json.RawMessage(x.Config), "activeRuleId": x.ActiveRuleID}
	var raw struct {
		ID           int64           `json:"id"`
		Name         string          `json:"name"`
		Description  string          `json:"description"`
		Config       json.RawMessage `json:"config"`
		ActiveRuleID *int64          `json:"activeRuleId"`
		UpdatedAt    string          `json:"updatedAt"`
	}
	e := s.call("save_config", item, 0, &raw)
	t, _ := time.Parse(time.RFC3339Nano, raw.UpdatedAt)
	return ConfigRecord{raw.ID, raw.Name, raw.Description, raw.Config, raw.ActiveRuleID, t}, e
}
func (s *Store) DeleteConfig(id int64) error { return s.call("delete_config", nil, id, nil) }
func (s *Store) ListRules() ([]RuleRecord, error) {
	var raw []struct {
		ID          int64  `json:"id"`
		Name        string `json:"name"`
		Description string `json:"description"`
		Code        string `json:"code"`
		Version     int    `json:"version"`
		UpdatedAt   string `json:"updatedAt"`
	}
	e := s.call("rules", nil, 0, &raw)
	out := make([]RuleRecord, 0, len(raw))
	for _, x := range raw {
		t, _ := time.Parse(time.RFC3339Nano, x.UpdatedAt)
		out = append(out, RuleRecord{x.ID, x.Name, x.Description, x.Code, x.Version, t})
	}
	return out, e
}
func (s *Store) SaveRule(x RuleRecord) (RuleRecord, error) {
	var raw struct {
		ID          int64  `json:"id"`
		Name        string `json:"name"`
		Description string `json:"description"`
		Code        string `json:"code"`
		Version     int    `json:"version"`
		UpdatedAt   string `json:"updatedAt"`
	}
	e := s.call("save_rule", x, 0, &raw)
	t, _ := time.Parse(time.RFC3339Nano, raw.UpdatedAt)
	return RuleRecord{raw.ID, raw.Name, raw.Description, raw.Code, raw.Version, t}, e
}
func (s *Store) DeleteRule(id int64) error { return s.call("delete_rule", nil, id, nil) }
