from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from src.ingestion.splitter import load_all_docs, text_split
from src.ingestion.vector_store import initialize_vector_store


class MultiDocumentIngestionTests(unittest.TestCase):
    def test_loads_sorted_pdfs_and_attaches_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_dir = Path(temp_dir)
            (pdf_dir / "b_report.pdf").touch()
            (pdf_dir / "a_report.pdf").touch()

            def create_loader(path: str) -> Mock:
                document = Document(
                    page_content="report page",
                    metadata={"page": 0, "source": path},
                )
                loader = Mock()
                loader.load.return_value = [document]
                return loader

            with patch(
                "src.ingestion.splitter.PyPDFLoader",
                side_effect=create_loader,
            ) as loader_factory:
                documents = load_all_docs(pdf_dir)

            self.assertEqual(
                [Path(call.args[0]).name for call in loader_factory.call_args_list],
                ["a_report.pdf", "b_report.pdf"],
            )
            self.assertEqual(
                [document.metadata["source_file"] for document in documents],
                ["a_report.pdf", "b_report.pdf"],
            )
            self.assertEqual(
                [document.metadata["doc_id"] for document in documents],
                ["a_report", "b_report"],
            )
            self.assertTrue(all(document.metadata["page"] == 0 for document in documents))

    def test_load_all_docs_rejects_empty_pdf_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(FileNotFoundError, "No PDF files found"):
                load_all_docs(temp_dir)

    def test_split_preserves_document_metadata(self) -> None:
        document = Document(
            page_content="financial results " * 150,
            metadata={"source_file": "report.pdf", "page": 2, "doc_id": "report"},
        )

        chunks = text_split([document])

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(chunk.metadata == document.metadata for chunk in chunks)
        )

    @patch("src.ingestion.vector_store.text_split")
    @patch("src.ingestion.vector_store.load_all_docs")
    @patch("src.ingestion.vector_store.vector_store")
    def test_force_rebuild_recreates_collection_and_indexes_all_docs(
        self,
        vector_store_factory: Mock,
        load_all_docs_mock: Mock,
        text_split_mock: Mock,
    ) -> None:
        existing_store = Mock()
        rebuilt_store = Mock()
        rebuilt_store.get.return_value = {"ids": []}
        raw_document = Document(page_content="raw", metadata={})
        chunk = Document(page_content="chunk", metadata={})
        vector_store_factory.side_effect = [existing_store, rebuilt_store]
        vector_store_factory.cache_clear = Mock()
        load_all_docs_mock.return_value = [raw_document]
        text_split_mock.return_value = [chunk]

        result = initialize_vector_store(force_rebuild=True)

        existing_store.delete_collection.assert_called_once_with()
        vector_store_factory.cache_clear.assert_called_once_with()
        load_all_docs_mock.assert_called_once()
        text_split_mock.assert_called_once_with([raw_document])
        rebuilt_store.add_documents.assert_called_once_with([chunk])
        self.assertIs(result, rebuilt_store)


if __name__ == "__main__":
    unittest.main()
