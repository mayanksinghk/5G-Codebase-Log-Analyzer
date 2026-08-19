import os
import subprocess
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from dotenv import load_dotenv
from tqdm import tqdm

from langchain_core.documents import Document
# from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import Language as LangchainLanguage, RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore
from neo4j import GraphDatabase, Driver
import tree_sitter_cpp
from tree_sitter import Language, Parser


class IngestionPipeline:
    """Automated ingestion pipeline for parsing, chunking, and embedding
    Markdown documentation and C++ codebases into Qdrant and Neo4j.
    """

    def __init__(
        self,
        # Database
        qdrant_host: Optional[str] = None,
        qdrant_port: Optional[str] = None,
        neo4j_uri: Optional[str] = None,
        neo4j_user: Optional[str] = None,
        neo4j_password: Optional[str] = None,
        # Embedding model
        embedding_model_name: Optional[str] = None,
        # Data sources
        data_input_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        repo_url: Optional[str] = None,
        clone_dir: Optional[str] = None,
        code_collection: Optional[str] = None,
        # Other configurations
        batch_size: int = 512,
        device: Optional[str] = None,
        dotenv_path: Optional[str] = None,
    ):
        # Load environment variables
        env_file = dotenv_path or os.path.join(os.path.dirname(__file__), "../.env")
        load_dotenv(dotenv_path=env_file)

        # Configuration with environment variable fallbacks
        self.qdrant_host = qdrant_host or os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port = qdrant_port or os.getenv("QDRANT_PORT", "6333")
        self.qdrant_url = f"http://{self.qdrant_host}:{self.qdrant_port}"
        self.neo4j_uri = neo4j_uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_user = neo4j_user or os.getenv("NEO4J_USERNAME", "none")
        self.neo4j_password = neo4j_password or os.getenv("NEO4J_PASSWORD", "none")

        self.embedding_model_name = embedding_model_name or os.getenv(
            "EMBEDDING_MODEL_NAME", "BAAI/bge-large-en-v1.5"
        )
        self.data_input_dir = data_input_dir or os.getenv(
            "DATA_INPUT_DIR", "./auxiliary_corpus/5G"
        )
        self.collection_name = collection_name or os.getenv("COLLECTION_NAME", "5G")
        self.repo_url = repo_url or os.getenv("SRSRAN_REPO_URL")
        self.clone_dir = clone_dir or os.getenv(
            "CLONE_DIR", "/app/Data/srsran_codebase"
        )
        self.code_collection = code_collection or os.getenv(
            "CODE_COLLECTION", "srsran_code"
        )
        self.batch_size = batch_size

        # Determine compute device
        if device:
            self.device = device
        else:
            self.device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

        # Lazy-initialized components
        self._embed_engine: Optional[FastEmbedEmbeddings] = None
        self._neo4j_driver: Optional[Driver] = None

    @property
    def embed_engine(self) -> FastEmbedEmbeddings:
        """Initializes and caches the embedding model."""
        if self._embed_engine is None:
            print(f"Loading local weights for: {self.embedding_model_name} (Device: {self.device})...")
            self._embed_engine = FastEmbedEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"device": self.device},
            )
        return self._embed_engine

    @property
    def neo4j_driver(self) -> Driver:
        """Initializes and caches the Neo4j driver connection and ensures constraints."""
        if self._neo4j_driver is None:
            # Handle NEO4J_AUTH=none scenario
            auth = None
            if self.neo4j_user and self.neo4j_password and self.neo4j_user.lower() != "none":
                auth = (self.neo4j_user, self.neo4j_password)

            self._neo4j_driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=auth,
            )
            with self._neo4j_driver.session() as session:
                self._init_neo4j_schema(session)

        return self._neo4j_driver

    def clone_or_pull_repo(self) -> bool:
        """Clones the target repository or pulls the latest changes if already present."""
        if not self.repo_url:
            print("[Code Ingest] SRSRAN_REPO_URL is missing. Skipping code ingestion.")
            return False

        os.makedirs(os.path.dirname(self.clone_dir), exist_ok=True)

        if not os.path.exists(self.clone_dir):
            print(f"[Code Ingest] Cloning {self.repo_url} into {self.clone_dir}...")
            subprocess.check_call(["git", "clone", self.repo_url, self.clone_dir])
        else:
            print("[Code Ingest] Repository already exists. Pulling latest changes...")
            subprocess.check_call(["git", "-C", self.clone_dir, "pull"])
        return True

    @staticmethod
    def parse_markdown_with_frontmatter(file_path: str) -> Dict[str, Any]:
        """Extracts YAML frontmatter metadata and markdown body from a file."""
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        metadata: Dict[str, Any] = {
            "title": os.path.basename(file_path).replace(".md", ""),
            "source": "unknown",
            "url": "unknown",
            "authority_level": "supplementary",
            "technology": "5G",
        }

        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                frontmatter_raw = parts[1]
                content_body = parts[2].strip()

                for line in frontmatter_raw.strip().split("\n"):
                    if ":" in line:
                        key, value = line.split(":", 1)
                        metadata[key.strip().lower()] = value.strip().strip('"').strip("'")

                return {"metadata": metadata, "body": content_body}

        return {"metadata": metadata, "body": content.strip()}

    def _upload_in_batches(
        self,
        documents: List[Document],
        collection_name: str,
        desc: str = "Ingestion",
    ) -> None:
        """Helper method to upload documents to Qdrant in batches."""
        if not documents:
            return

        _ = self.embed_engine

        vector_store = None
        for i in tqdm(range(0, len(documents), self.batch_size), desc=desc, unit="batch"):
            batch = documents[i : i + self.batch_size]
            if vector_store is None:
                vector_store = QdrantVectorStore.from_documents(
                    documents=batch,
                    embedding=self.embed_engine,
                    url=self.qdrant_url,
                    collection_name=collection_name,
                    force_recreate=True,
                )
            else:
                vector_store.add_documents(documents=batch)

    def ingest_markdown_specs(self) -> None:
        """Discovers, parses, chunks, and indexes markdown documentation."""
        absolute_path = os.path.abspath(self.data_input_dir)
        print(f"Scanning markdown files inside: {absolute_path}...")

        raw_documents: List[Document] = []
        if os.path.exists(absolute_path):
            for root, _, files in os.walk(absolute_path):
                for file_name in files:
                    if file_name.endswith(".md"):
                        full_path = os.path.join(root, file_name)
                        parsed = self.parse_markdown_with_frontmatter(full_path)
                        doc = Document(
                            page_content=parsed["body"],
                            metadata=parsed["metadata"],
                        )
                        raw_documents.append(doc)

        if not raw_documents:
            print(f"Warning: No markdown files found in {absolute_path}.")
            return

        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        chunked_docs = splitter.split_documents(raw_documents)
        print(f"Created {len(chunked_docs)} chunks from {len(raw_documents)} markdown files.")

        print(f"Connecting to Qdrant collection: '{self.collection_name}' at {self.qdrant_url}...")
        self._upload_in_batches(
            documents=chunked_docs,
            collection_name=self.collection_name,
            desc="Spec Ingestion",
        )
        print("Markdown vector database ingestion completed successfully.")

    def ingest_codebase(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        extensions: Optional[Set[str]] = None,
    ) -> None:
        """Parses, chunks, and uploads source code to Qdrant."""
        if not self.clone_or_pull_repo():
            return

        cpp_extensions = extensions or {".cc", ".cpp", ".h", ".hpp", ".c"}
        cpp_splitter = RecursiveCharacterTextSplitter.from_language(
            language=LangchainLanguage.CPP,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        documents: List[Document] = []
        print("[Code Ingest] Parsing C++ Source Files for Vector Store...")

        for root, _, files in os.walk(self.clone_dir):
            for file in files:
                if Path(file).suffix in cpp_extensions:
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            code = f.read()

                        relative_path = os.path.relpath(file_path, self.clone_dir)
                        chunks = cpp_splitter.split_text(code)

                        for chunk in chunks:
                            doc = Document(
                                page_content=chunk,
                                metadata={
                                    "file_path": relative_path,
                                    "title": relative_path,
                                    "type": "cpp_source",
                                    "url": (
                                        f"{self.repo_url}/blob/main/{relative_path}"
                                        if self.repo_url
                                        else relative_path
                                    ),
                                },
                            )
                            documents.append(doc)
                    except Exception as e:
                        print(f"Skipping {file} due to read error: {e}")

        if not documents:
            print("[Code Ingest] No source code files found.")
            return

        print(f"[Code Ingest] Uploading {len(documents)} code chunks to collection '{self.code_collection}'...")
        self._upload_in_batches(
            documents=documents,
            collection_name=self.code_collection,
            desc="Code Ingestion",
        )
        print("[Code Ingest] Successfully indexed codebase in vector store!")

    def __del__(self):
        """Ensures that the Neo4j driver is closed upon garbage collection."""
        if hasattr(self, "_neo4j_driver") and self._neo4j_driver is not None:
            try:
                self._neo4j_driver.close()
            except Exception:
                pass

    @staticmethod
    def _parse_cpp_entities(code: str, relative_path: str):
        # 1. Initialize the C++ AST Parser
        CPP_LANGUAGE = Language(tree_sitter_cpp.language())
        parser = Parser(CPP_LANGUAGE)
        # parser.set_language(CPP_LANGUAGE)
        
        # 2. Parse the code into an AST
        tree = parser.parse(bytes(code, "utf8"))
        root_node = tree.root_node
        
        classes = []
        functions = []
        includes = []
        
        # 3. Traverse the AST to find entities
        def traverse(node):
            if node.type == "class_specifier" or node.type == "struct_specifier":
                # Extract the class name
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = code[name_node.start_byte:name_node.end_byte]
                    classes.append({
                        "name": name,
                        "file_path": relative_path,
                        "id": f"{relative_path}::{name}"
                    })
                    
            elif node.type == "function_definition":
                # Extract the function signature
                decl_node = node.child_by_field_name("declarator")
                if decl_node:
                    func_name = code[decl_node.start_byte:decl_node.end_byte]
                    functions.append({
                        "name": func_name,
                        "file_path": relative_path,
                        "id": f"{relative_path}::{func_name}"
                    })
                    
            elif node.type == "preproc_include":
                path_node = node.child_by_field_name("path")
                if path_node:
                    path = code[path_node.start_byte:path_node.end_byte]
                    includes.append({
                        "target": path.strip('"<>\n'),
                        "is_local": path.startswith('"')
                    })

            # Recursively walk the rest of the file
            for child in node.children:
                traverse(child)

        traverse(root_node)
        
        return {
            "includes": includes,
            "classes": classes,
            "functions": functions
        }

    def _init_neo4j_schema(self, session) -> None:
        """Creates unique constraints to accelerate graph traversal and upserts."""
        constraints = [
            "CREATE CONSTRAINT file_path_unique IF NOT EXISTS FOR (f:File) REQUIRE f.path IS UNIQUE",
            "CREATE CONSTRAINT class_id_unique IF NOT EXISTS FOR (c:Class) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT func_id_unique IF NOT EXISTS FOR (fn:Function) REQUIRE fn.id IS UNIQUE",
        ]
        for query in constraints:
            session.run(query)

    def ingest_codebase_to_neo4j(
        self,
        extensions: Optional[Set[str]] = None,
        batch_size: int = 100,
    ) -> None:
        """Parses the codebase and populates a Neo4j knowledge graph."""
        if not self.clone_or_pull_repo():
            return

        cpp_extensions = extensions or {".cc", ".cpp", ".h", ".hpp", ".c"}
        file_entries: List[Dict[str, Any]] = []

        print("[Neo4j Ingest] Parsing C++ structure for graph creation...")
        for root, _, files in os.walk(self.clone_dir):
            for file in files:
                if Path(file).suffix in cpp_extensions:
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            code = f.read()

                        relative_path = os.path.relpath(file_path, self.clone_dir)
                        entities = self._parse_cpp_entities(code, relative_path)

                        file_entries.append({
                            "path": relative_path,
                            "name": file,
                            "extension": Path(file).suffix,
                            "url": f"{self.repo_url}/blob/main/{relative_path}" if self.repo_url else relative_path,
                            "includes": entities["includes"],
                            "classes": entities["classes"],
                            "functions": entities["functions"],
                        })
                    except Exception as e:
                        print(f"Skipping {file} due to read error: {e}")

        if not file_entries:
            print("[Neo4j Ingest] No source files found to build graph.")
            return

        print(f"[Neo4j Ingest] Connecting to Neo4j at {self.neo4j_uri}...")
        with self.neo4j_driver.session() as session:
            cypher_query = """
            UNWIND $batch AS fData
            
            // 1. Create or match the File node
            MERGE (f:File {path: fData.path})
            ON CREATE SET 
                f.name = fData.name, 
                f.extension = fData.extension, 
                f.url = fData.url
            
            // 2. Link Included Headers / Files
            WITH f, fData
            UNWIND fData.includes AS inc
            MERGE (target:File {path: inc.target})
            MERGE (f)-[:INCLUDES {is_local: inc.is_local}]->(target)
            
            // 3. Create Classes and connect to File
            WITH f, fData
            UNWIND fData.classes AS cls
            MERGE (c:Class {id: cls.id})
            ON CREATE SET c.name = cls.name, c.file_path = cls.file_path
            MERGE (f)-[:DEFINES]->(c)
            
            // 4. Create Functions and connect to File
            WITH f, fData
            UNWIND fData.functions AS fn
            MERGE (func:Function {id: fn.id})
            ON CREATE SET 
                func.name = fn.name, 
                func.arguments = fn.arguments, 
                func.file_path = fn.file_path
            MERGE (f)-[:DEFINES]->(func)
            """

            print(f"[Neo4j Ingest] Uploading {len(file_entries)} files to graph in batches...")
            for i in tqdm(range(0, len(file_entries), batch_size), desc="Neo4j Ingestion", unit="batch"):
                batch = file_entries[i : i + batch_size]
                session.run(cypher_query, {"batch": batch})

        print("[Neo4j Ingest] Codebase graph ingestion completed successfully!")

    def run(self) -> None:
        """Executes the full automated end-to-end ingestion pipeline."""
        print("Starting Automated Ingestion Pipeline...")
        
        # # 1. Qdrant Markdown Specs
        # try:
        #     self.ingest_markdown_specs()
        # except Exception as e:
        #     print(f"❌ [Error] Markdown ingestion failed: {e}")

        # 2. Qdrant Codebase
        try:
            self.ingest_codebase()
        except Exception as e:
            print(f"❌ [Error] Qdrant Codebase ingestion failed: {e}")

        # 3. Neo4j Codebase Graph
        # try:
        #     print("\n--- Starting Neo4j Ingestion ---")
        #     self.ingest_codebase_to_neo4j()
        # except Exception as e:
        #     print(f"\n❌ [CRITICAL ERROR] Neo4j Ingestion crashed! Reason:")
        #     import traceback
        #     traceback.print_exc()

        # print("\nAll ingestion tasks completed.")


if __name__ == "__main__":
    pipeline = IngestionPipeline()
    pipeline.run()