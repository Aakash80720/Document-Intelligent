"""
Document Loader - Load documents from various sources.
"""

import asyncio
import mimetypes
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from ai_agent.core.constants import SUPPORTED_DOCUMENT_TYPES
from ai_agent.core.enums import DocumentType
from ai_agent.core.exceptions import DocumentLoadError
from ai_agent.core.interfaces import IDocumentLoader
from ai_agent.core.logger import get_logger
from ai_agent.schemas.document_schemas import Document, DocumentMetadata

logger = get_logger(__name__)


class BaseDocumentLoader(IDocumentLoader, ABC):
    """Abstract base class for document loaders."""

    def __init__(self):
        self._supported_extensions: List[str] = []

    @abstractmethod
    async def load(self, file_path: str) -> List[Document]:
        """Load documents from file."""
        pass

    def supported_extensions(self) -> List[str]:
        """Return list of supported file extensions."""
        return self._supported_extensions

    def _create_metadata(self, file_path: str, **kwargs) -> DocumentMetadata:
        """Create document metadata from file path."""
        path = Path(file_path)
        return DocumentMetadata(
            source=str(path.absolute()),
            filename=path.name,
            file_type=path.suffix.lower(),
            file_size=path.stat().st_size if path.exists() else None,
            **kwargs,
        )


class TextDocumentLoader(BaseDocumentLoader):
    """Loader for plain text files."""

    def __init__(self, encoding: str = "utf-8"):
        super().__init__()
        self._supported_extensions = [".txt", ".md", ".markdown"]
        self.encoding = encoding

    async def load(self, file_path: str) -> List[Document]:
        """Load text document."""
        try:
            path = Path(file_path)
            if not path.exists():
                raise DocumentLoadError(file_path, "File does not exist")

            content = await asyncio.to_thread(path.read_text, encoding=self.encoding)
            metadata = self._create_metadata(file_path)

            return [Document(content=content, metadata=metadata)]

        except Exception as e:
            logger.error(f"Failed to load text document: {file_path}", exc_info=True)
            raise DocumentLoadError(file_path, str(e))


class PDFDocumentLoader(BaseDocumentLoader):
    """Loader for PDF files."""

    def __init__(self):
        super().__init__()
        self._supported_extensions = [".pdf"]

    async def load(self, file_path: str) -> List[Document]:
        """Load PDF document."""
        try:
            from pypdf import PdfReader

            path = Path(file_path)
            if not path.exists():
                raise DocumentLoadError(file_path, "File does not exist")

            documents = []
            reader = await asyncio.to_thread(PdfReader, file_path)
            total_pages = len(reader.pages)

            for page_num, page in enumerate(reader.pages, start=1):
                content = await asyncio.to_thread(page.extract_text)
                if content.strip():
                    metadata = self._create_metadata(
                        file_path,
                        page_number=page_num,
                        total_pages=total_pages,
                    )
                    documents.append(Document(content=content, metadata=metadata))

            logger.info(f"Loaded PDF with {len(documents)} pages: {file_path}")
            return documents

        except ImportError:
            raise DocumentLoadError(file_path, "pypdf package not installed")
        except Exception as e:
            logger.error(f"Failed to load PDF: {file_path}", exc_info=True)
            raise DocumentLoadError(file_path, str(e))


class DocxDocumentLoader(BaseDocumentLoader):
    """Loader for DOCX files."""

    def __init__(self):
        super().__init__()
        self._supported_extensions = [".docx", ".doc"]

    async def load(self, file_path: str) -> List[Document]:
        """Load DOCX document."""
        try:
            from docx import Document as DocxDocument

            path = Path(file_path)
            if not path.exists():
                raise DocumentLoadError(file_path, "File does not exist")

            doc = await asyncio.to_thread(DocxDocument, file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            content = "\n\n".join(paragraphs)

            metadata = self._create_metadata(file_path)
            return [Document(content=content, metadata=metadata)]

        except ImportError:
            raise DocumentLoadError(file_path, "python-docx package not installed")
        except Exception as e:
            logger.error(f"Failed to load DOCX: {file_path}", exc_info=True)
            raise DocumentLoadError(file_path, str(e))


class HTMLDocumentLoader(BaseDocumentLoader):
    """Loader for HTML files."""

    def __init__(self):
        super().__init__()
        self._supported_extensions = [".html", ".htm"]

    async def load(self, file_path: str) -> List[Document]:
        """Load HTML document."""
        try:
            from bs4 import BeautifulSoup

            path = Path(file_path)
            if not path.exists():
                raise DocumentLoadError(file_path, "File does not exist")

            html_content = await asyncio.to_thread(path.read_text, encoding="utf-8")
            soup = BeautifulSoup(html_content, "html.parser")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            content = soup.get_text(separator="\n", strip=True)
            metadata = self._create_metadata(file_path)

            return [Document(content=content, metadata=metadata)]

        except ImportError:
            raise DocumentLoadError(file_path, "beautifulsoup4 package not installed")
        except Exception as e:
            logger.error(f"Failed to load HTML: {file_path}", exc_info=True)
            raise DocumentLoadError(file_path, str(e))


class CSVDocumentLoader(BaseDocumentLoader):
    """Loader for CSV files."""

    def __init__(self):
        super().__init__()
        self._supported_extensions = [".csv"]

    async def load(self, file_path: str) -> List[Document]:
        """Load CSV document."""
        try:
            import csv

            path = Path(file_path)
            if not path.exists():
                raise DocumentLoadError(file_path, "File does not exist")

            documents = []

            def read_csv():
                with open(file_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    return list(reader)

            rows = await asyncio.to_thread(read_csv)

            for i, row in enumerate(rows):
                content = "\n".join([f"{k}: {v}" for k, v in row.items()])
                metadata = self._create_metadata(
                    file_path,
                    custom_metadata={"row_number": i + 1},
                )
                documents.append(Document(content=content, metadata=metadata))

            return documents

        except Exception as e:
            logger.error(f"Failed to load CSV: {file_path}", exc_info=True)
            raise DocumentLoadError(file_path, str(e))


class DocumentLoaderFactory:
    """Factory for creating document loaders."""

    _loaders: Dict[str, Type[BaseDocumentLoader]] = {
        ".txt": TextDocumentLoader,
        ".md": TextDocumentLoader,
        ".markdown": TextDocumentLoader,
        ".pdf": PDFDocumentLoader,
        ".docx": DocxDocumentLoader,
        ".doc": DocxDocumentLoader,
        ".html": HTMLDocumentLoader,
        ".htm": HTMLDocumentLoader,
        ".csv": CSVDocumentLoader,
    }

    @classmethod
    def get_loader(cls, file_path: str) -> BaseDocumentLoader:
        """Get appropriate loader for file type."""
        ext = Path(file_path).suffix.lower()
        loader_class = cls._loaders.get(ext)

        if loader_class is None:
            raise DocumentLoadError(file_path, f"Unsupported file type: {ext}")

        return loader_class()

    @classmethod
    def register_loader(cls, extension: str, loader_class: Type[BaseDocumentLoader]) -> None:
        """Register a custom loader for an extension."""
        cls._loaders[extension.lower()] = loader_class


class UniversalDocumentLoader:
    """Universal document loader that handles all supported file types."""

    def __init__(self):
        self.factory = DocumentLoaderFactory()
        self.logger = get_logger(__name__)

    async def load(self, file_path: str) -> List[Document]:
        """Load document using appropriate loader."""
        loader = self.factory.get_loader(file_path)
        self.logger.info(f"Loading document with {loader.__class__.__name__}: {file_path}")
        return await loader.load(file_path)

    async def load_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        extensions: Optional[List[str]] = None,
    ) -> List[Document]:
        """Load all documents from a directory."""
        path = Path(directory_path)
        if not path.is_dir():
            raise DocumentLoadError(directory_path, "Not a directory")

        allowed_extensions = extensions or list(SUPPORTED_DOCUMENT_TYPES)
        pattern = "**/*" if recursive else "*"

        documents = []
        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in allowed_extensions:
                try:
                    docs = await self.load(str(file_path))
                    documents.extend(docs)
                except DocumentLoadError as e:
                    self.logger.warning(f"Skipping file due to error: {e.message}")

        self.logger.info(f"Loaded {len(documents)} documents from {directory_path}")
        return documents
