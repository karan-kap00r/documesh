# PostgreSQL + pgvector with DocuMesh initdb scripts baked in.
# Pinned base image; nothing floating.
FROM pgvector/pgvector:0.8.0-pg16

COPY deployment/docker/initdb/ /docker-entrypoint-initdb.d/
