-- Extension setup, run once by the postgres entrypoint on first init.
-- Same version gate as the upstream demo: the course requires pg_textsearch
-- >= 1.5.1 (PGDG currently ships 1.6.1 for PG18).
CREATE EXTENSION IF NOT EXISTS pg_textsearch;
CREATE EXTENSION IF NOT EXISTS vector;

SELECT extname, extversion FROM pg_extension
WHERE extname IN ('pg_textsearch', 'vector');

DO $$
DECLARE v text;
BEGIN
  SELECT extversion INTO v FROM pg_extension WHERE extname = 'pg_textsearch';
  IF string_to_array(v, '.')::int[] < ARRAY[1, 5, 1] THEN
    RAISE EXCEPTION 'Requires pg_textsearch >= 1.5.1; installed %. Update the image first.', v;
  END IF;
END $$;

SET default_text_search_config = 'english';