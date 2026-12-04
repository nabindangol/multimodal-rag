-- The project's default privileges gave service_role no DML on new tables
-- ("permission denied for table rag_documents"). Grant it explicitly, and
-- remove the leftover anon/authenticated privileges (TRUNCATE bypasses RLS).
revoke all on public.rag_documents, public.rag_chunks from anon, authenticated;
revoke all on sequence public.rag_chunks_id_seq from anon, authenticated;
grant select, insert, update, delete on public.rag_documents, public.rag_chunks to service_role;
grant usage, select on sequence public.rag_chunks_id_seq to service_role;
