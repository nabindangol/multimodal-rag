-- Applied to project hrclhheibrdoqyzvyhpr via the Supabase MCP (migration "rag_multimodal_init").
-- Kept here for reference / re-creating the schema elsewhere.

create extension if not exists vector with schema extensions;

create table public.rag_documents (
  id uuid primary key default gen_random_uuid(),
  filename text not null,
  mime_type text not null,
  modality text not null check (modality in ('text','pdf','image','audio','video')),
  local_path text not null,
  status text not null default 'pending' check (status in ('pending','processing','embedded','error')),
  error text,
  created_at timestamptz not null default now()
);

create table public.rag_chunks (
  id bigserial primary key,
  document_id uuid not null references public.rag_documents(id) on delete cascade,
  chunk_index int not null,
  modality text not null,
  content_text text,
  page int,
  start_sec double precision,
  end_sec double precision,
  embedding extensions.vector(1536) not null,
  created_at timestamptz not null default now()
);

create index rag_chunks_document_id_idx on public.rag_chunks(document_id);
create index rag_chunks_embedding_hnsw on public.rag_chunks using hnsw (embedding extensions.vector_cosine_ops);

-- No public policies: only the service role (used server-side by the app) can read/write.
alter table public.rag_documents enable row level security;
alter table public.rag_chunks enable row level security;

create or replace function public.match_rag_chunks(
  query_embedding extensions.vector(1536),
  match_count int default 8,
  modality_filter text default null
)
returns table (
  chunk_id bigint, document_id uuid, filename text, mime_type text, local_path text,
  modality text, chunk_index int, content_text text, page int,
  start_sec double precision, end_sec double precision, similarity double precision
)
language sql stable
security invoker
set search_path = ''
as $$
  select c.id, c.document_id, d.filename, d.mime_type, d.local_path, c.modality,
         c.chunk_index, c.content_text, c.page, c.start_sec, c.end_sec,
         1 - (c.embedding operator(extensions.<=>) query_embedding) as similarity
  from public.rag_chunks c
  join public.rag_documents d on d.id = c.document_id
  where modality_filter is null or c.modality = modality_filter
  order by c.embedding operator(extensions.<=>) query_embedding
  limit match_count;
$$;

revoke execute on function public.match_rag_chunks(extensions.vector, int, text) from public, anon, authenticated;
grant execute on function public.match_rag_chunks(extensions.vector, int, text) to service_role;
