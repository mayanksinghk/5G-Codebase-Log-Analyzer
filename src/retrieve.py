import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

from neo4j import GraphDatabase, Driver
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from qdrant_client import QdrantClient

class RetrievalEngine:
    """
    Centralized Retrieval Engine for Code Graph RAG.
    Handles multi-hop Neo4j graph traversals and Qdrant semantic vector searches
    specifically designed for 5G log analysis.
    """

    def __init__(self, dotenv_path: Optional[str] = None):
        load_dotenv(dotenv_path=dotenv_path or os.path.join(os.path.dirname(__file__), "../.env"))

        # 1. Initialize FastEmbed (CPU Optimized)
        self.embedding_model = FastEmbedEmbeddings(
            model_name=os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
        )

        # 2. Initialize Qdrant Connections
        qdrant_url = f"http://{os.getenv('QDRANT_HOST', 'localhost')}:{os.getenv('QDRANT_PORT', '6333')}"
        self.qdrant_client = QdrantClient(url=qdrant_url)
        
        self.code_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=os.getenv("CODE_COLLECTION", "srsran_code"),
            embedding=self.embedding_model,
        )
        
        self.spec_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=os.getenv("COLLECTION_NAME", "5G"),
            embedding=self.embedding_model,
        )

        # 3. Initialize Neo4j Connection
        neo4j_user = os.getenv("NEO4J_USERNAME", "none")
        neo4j_password = os.getenv("NEO4J_PASSWORD", "none")
        auth = None if neo4j_user.lower() == "none" else (neo4j_user, neo4j_password)
        
        self.neo4j_driver: Driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=auth
        )

    def __del__(self):
        """Ensure database connections are safely closed."""
        if hasattr(self, 'neo4j_driver') and self.neo4j_driver:
            self.neo4j_driver.close()

    # =========================================================================
    # VECTOR RETRIEVAL (QDRANT)
    # =========================================================================

    def search_codebase(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Semantically searches the C++ codebase for specific logic or error messages.
        Useful for finding the implementation details of a failing component.
        """
        return self.code_store.similarity_search(query, k=top_k)

    def search_5g_specs(self, query: str, top_k: int = 3) -> List[Document]:
        """
        Semantically searches the 3GPP/5G markdown specifications.
        Used to find theoretical explanations for why a specific implementation failed.
        """
        return self.spec_store.similarity_search(query, k=top_k)

    # =========================================================================
    # MULTI-HOP GRAPH RETRIEVAL (NEO4J)
    # =========================================================================

    def multi_hop_architecture_search(self, function_or_class_name: str, hop_depth: int = 2) -> Dict[str, Any]:
        """
        Multi-hop traversal: Discovers the blast radius of an error.
        Given a function/class from a log trace, this finds its defining file,
        and traverses `[:INCLUDES]` relationships up to `hop_depth` to find dependent files
        and their respective functions.
        """
        depth = int(hop_depth)
        
        cypher_query = f"""
        // Hop 1: Match the specific Function or Class and the File that defines it
        MATCH (target)<-[:DEFINES]-(origin_file:File)
        WHERE target.name CONTAINS $name AND (target:Function OR target:Class)
        
        // Hop 2: Traverse INCLUDES relationships up to hop_depth
        OPTIONAL MATCH path = (origin_file)-[:INCLUDES*1..{depth}]-(related_file:File)
        
        // Return a structured architectural map
        RETURN 
            origin_file.path AS origin_path,
            target.name AS entity_name,
            labels(target) AS entity_type,
            collect(DISTINCT related_file.path) AS related_dependencies
        LIMIT 5
        """
        
        with self.neo4j_driver.session() as session:
            result = session.run(cypher_query, name=function_or_class_name)
            records = [record.data() for record in result]
            
        return {"architecture_context": records}

    def get_file_definition_context(self, file_path: str) -> Dict[str, Any]:
        """
        Returns all Classes and Functions defined within a specific file.
        Useful when a log file throws a segmentation fault at a specific file path.
        """
        cypher_query = """
        MATCH (f:File)-[:DEFINES]->(entity)
        WHERE f.path CONTAINS $file_path
        RETURN 
            f.path AS file,
            collect(CASE WHEN 'Function' IN labels(entity) THEN entity.name ELSE null END) AS functions,
            collect(CASE WHEN 'Class' IN labels(entity) THEN entity.name ELSE null END) AS classes
        """
        with self.neo4j_driver.session() as session:
            result = session.run(cypher_query, file_path=file_path)
            return result.single().data() if result.peek() else {}