-- Extension setup, run once by the postgres entrypoint on first init.
-- The store layer creates its own tables and indexes on first connection
-- (PostgresInvoiceStore / PostgresChunkStore ensure their schema); this
-- file only installs the extensions and gates the version.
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

-- Persist the text-search config for this database: the C-locale initdb
-- would otherwise leave it at 'simple', which tokenizes differently from
-- the english config the store contracts expect. The app pool also sets
-- this per connection; the belt-and-suspenders covers psql and scripts.
-- (ALTER DATABASE has no CURRENT keyword — resolve the name dynamically.)
DO $$
DECLARE db text;
BEGIN
  SELECT current_database() INTO db;
  EXECUTE format('ALTER DATABASE %I SET default_text_search_config = ''english''', db);
END $$;