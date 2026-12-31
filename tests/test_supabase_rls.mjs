// Optional integration check using PGlite (PostgreSQL WASM).
// Pass the installed @electric-sql/pglite module URL as argument 1.
// Auth/storage schemas are synthetic fixtures; migration SQL is exact.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const {PGlite} = await import(process.argv[2] || '@electric-sql/pglite');
const db = new PGlite();
const A = '11111111-1111-4111-8111-111111111111';
const B = '22222222-2222-4222-8222-222222222222';
const P = '33333333-3333-4333-8333-333333333333';
const D = '44444444-4444-4444-8444-444444444444';
const hash = 'a'.repeat(64);
await db.exec(`
create role anon;
create role authenticated;
create schema auth;
create table auth.users(id uuid primary key);
insert into auth.users values ('${A}'), ('${B}');
create function auth.uid() returns uuid language sql stable as $$ select nullif(current_setting('request.jwt.claim.sub', true),'')::uuid $$;
create schema storage;
create table storage.buckets(id text primary key,name text,public boolean,file_size_limit bigint);
create table storage.objects(bucket_id text,name text);
create function storage.foldername(name text) returns text[] language sql immutable as $$ select string_to_array(name,'/') $$;
alter table storage.objects enable row level security;
grant usage on schema auth,storage,public to anon,authenticated;
grant select,insert on storage.objects to anon,authenticated;
`);
await db.exec(await readFile(new URL('../infrastructure/supabase/001_private_backups.sql', import.meta.url),'utf8'));
const asUser = async id => {
  await db.exec("reset role; set role authenticated;");
  await db.query("select set_config('request.jwt.claim.sub',$1,false)",[id]);
};
const select = async sql => (await db.query(sql)).rows;
let checks = 0;
await asUser(A);
await db.query("insert into public.automl_project_backups(owner_id,project_id,snapshot) values ($1,$2,'{}')",[A,P]);
await db.query("insert into public.automl_dataset_backups(owner_id,project_id,dataset_id,object_path,sha256,size_bytes,name) values ($1,$2,$3,$4,$5,10,'fixture')",[A,P,D,`${A}/${P}/${D}/${hash}`,hash]);
await db.query("insert into storage.objects values ('automl-private-data',$1)",[`${A}/${P}/${D}/${hash}`]);
assert.equal((await select("select * from public.automl_project_backups")).length,1); checks++;
assert.equal((await select("select * from public.automl_dataset_backups")).length,1); checks++;
assert.equal((await select("select * from storage.objects")).length,1); checks++;
await assert.rejects(db.query("insert into public.automl_project_backups(owner_id,project_id,snapshot) values ($1,$2,'{}')",[B,P])); checks++;
await assert.rejects(db.query("insert into storage.objects values ('automl-private-data',$1)",[`${B}/x`])); checks++;
await assert.rejects(db.query("update public.automl_project_backups set owner_id=$1 where project_id=$2",[B,P])); checks++;
await asUser(B);
assert.equal((await select("select * from public.automl_project_backups")).length,0); checks++;
assert.equal((await select("select * from public.automl_dataset_backups")).length,0); checks++;
assert.equal((await select("select * from storage.objects")).length,0); checks++;
assert.equal((await db.query("update public.automl_project_backups set snapshot='{\"bad\":true}' where owner_id=$1 returning *",[A])).rows.length,0); checks++;
await db.exec("reset role; set role anon");
await db.query("select set_config('request.jwt.claim.sub','',false)");
await assert.rejects(db.query("select * from public.automl_project_backups")); checks++;
await assert.rejects(db.query("select * from public.automl_dataset_backups")); checks++;
assert.equal((await select("select * from storage.objects")).length,0); checks++;
await db.exec("reset role");
assert.equal((await select("select public from storage.buckets where id='automl-private-data'"))[0].public,false); checks++;
console.log(`${checks} PostgreSQL migration policy checks passed (synthetic auth/storage schemas).`);
await db.close();
