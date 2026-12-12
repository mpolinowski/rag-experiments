# Postgres 18 + the two extensions the multisearch reproduction needs.
#
# Both extensions ship as PGDG Debian packages, and the official postgres
# image already configures the PGDG apt repo — so this is a package install,
# not a source build. vectorscale is NOT in PGDG; the semantic search uses
# pgvector's HNSW index instead of diskann (see README "Deviations").
FROM postgres:18

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      postgresql-18-pg-textsearch \
      postgresql-18-pgvector \
 && rm -rf /var/lib/apt/lists/*