-- Apply once in the intended Supabase project before enabling cloud mode.
-- No service role, public bucket, or cross-account write is required.
begin;
create table if not exists public.automl_project_backups (
  owner_id uuid not null references auth.users(id) on delete cascade,
  project_id uuid not null,
  snapshot jsonb not null,
  saved_at timestamptz not null default now(),
  primary key (owner_id, project_id)
);
create table if not exists public.automl_dataset_backups (
  owner_id uuid not null references auth.users(id) on delete cascade,
  project_id uuid not null,
  dataset_id uuid not null,
  object_path text not null,
  sha256 text not null check (sha256 ~ '^[a-f0-9]{64}$'),
  size_bytes bigint not null check (size_bytes between 1 and 10485760),
  name text not null,
  saved_at timestamptz not null default now(),
  primary key (owner_id, project_id, dataset_id),
  check (object_path = owner_id::text || '/' || project_id::text || '/' || dataset_id::text || '/' || sha256)
);
alter table public.automl_project_backups enable row level security;
alter table public.automl_dataset_backups enable row level security;
revoke all on public.automl_project_backups, public.automl_dataset_backups from anon, authenticated;
grant select, insert, update on public.automl_project_backups, public.automl_dataset_backups to authenticated;

create policy "automl_project_read_own" on public.automl_project_backups
  for select to authenticated using ((select auth.uid()) = owner_id);
create policy "automl_project_insert_own" on public.automl_project_backups
  for insert to authenticated with check ((select auth.uid()) = owner_id);
create policy "automl_project_update_own" on public.automl_project_backups
  for update to authenticated using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);
create policy "automl_dataset_read_own" on public.automl_dataset_backups
  for select to authenticated using ((select auth.uid()) = owner_id);
create policy "automl_dataset_insert_own" on public.automl_dataset_backups
  for insert to authenticated with check ((select auth.uid()) = owner_id);
create policy "automl_dataset_update_own" on public.automl_dataset_backups
  for update to authenticated using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);

-- Fail rather than silently repurpose an existing bucket with conflicting settings.
insert into storage.buckets (id, name, public, file_size_limit)
values ('automl-private-data', 'automl-private-data', false, 10485760);
create policy "automl_objects_read_own" on storage.objects
  for select to authenticated using (
    bucket_id = 'automl-private-data' and (storage.foldername(name))[1] = (select auth.uid())::text
  );
create policy "automl_objects_insert_own" on storage.objects
  for insert to authenticated with check (
    bucket_id = 'automl-private-data' and (storage.foldername(name))[1] = (select auth.uid())::text
  );
commit;
