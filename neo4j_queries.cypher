// Overview: show a small connected graph.
MATCH path = (a:Entity)-[r:RELATION]->(b:Entity)
RETURN path
LIMIT 100;

// Two-hop neighborhood around Tesla.
MATCH path = (tesla:Entity {name: "Tesla"})-[*1..2]-(neighbor:Entity)
RETURN path
LIMIT 100;

// Most connected entities.
MATCH (entity:Entity)-[relationship:RELATION]-()
RETURN
  entity.name AS entity,
  entity.entity_type AS entity_type,
  count(relationship) AS degree
ORDER BY degree DESC
LIMIT 20;

// Relationships supported by more than one extracted source span.
MATCH (source:Entity)-[relationship:RELATION]->(target:Entity)
WHERE relationship.support_count > 1
RETURN
  source.name AS subject,
  relationship.predicate AS predicate,
  target.name AS object,
  relationship.support_count AS support_count,
  relationship.source_documents AS source_documents
ORDER BY support_count DESC
LIMIT 50;
