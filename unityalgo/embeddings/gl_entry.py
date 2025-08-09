import frappe
import chromadb
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

# client = chromadb.Client()
# collection = client.get_or_create_collection(name="gl_entries")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


class GLEntryEmbedding:
	def __init__(self, *args, **kwds): ...

	def get_query_conditions(self):
		return "where is_cancelled = 0"

	def get_gl_entries(self):
		gl_entries = frappe.db.sql(
			"""
			SELECT posting_date, name, creation, modified, transaction_date, fiscal_year, due_date, account, account_currency, against, party_type, party, voucher_type, voucher_no, voucher_subtype, transaction_currency, against_voucher_type, against_voucher, voucher_detail_no, transaction_exchange_rate, debit_in_account_currency, debit, debit_in_transaction_currency, credit_in_account_currency, credit, credit_in_transaction_currency, cost_center, project, finance_book, company, is_opening, is_advance, to_rename, is_cancelled, remarks
			FROM `tabGL Entry`
			%s
			"""
			% (self.get_query_conditions()),
			as_dict=True,
		)
		return gl_entries

	def make_chunks(self, gl_entries: list) -> list:
		chunks = []
		for gl_entry in gl_entries:
			chunk = self.make_single_chunk(gl_entry)
			chunks.append(chunk)

		return chunks

	def make_all_embmedding(self) -> list:
		gl_entries = self.get_gl_entries()
		chunks = self.make_chunks(gl_entries)
		vector_embeddings = embeddings.embed_documents(chunks)
		print(vector_embeddings)
		return []

	def make_single_chunk(self, gl_entry: dict) -> str:
		chunk = (
			f"Name: {gl_entry.get('name')}\n"
			f"Creation: {gl_entry.get('creation')}\n"
			f"Modified: {gl_entry.get('modified')}\n"
			f"Posting Date: {gl_entry.get('posting_date')}\n"
			f"Transaction Date: {gl_entry.get('transaction_date')}\n"
			f"Fiscal Year: {gl_entry.get('fiscal_year')}\n"
			f"Due Date: {gl_entry.get('due_date')}\n"
			f"Account: {gl_entry.get('account')}\n"
			f"Account Currency: {gl_entry.get('account_currency')}\n"
			f"Against: {gl_entry.get('against')}\n"
			f"Party Type: {gl_entry.get('party_type')}\n"
			f"Party: {gl_entry.get('party')}\n"
			f"Voucher Type: {gl_entry.get('voucher_type')}\n"
			f"Voucher No: {gl_entry.get('voucher_no')}\n"
			f"Voucher Subtype: {gl_entry.get('voucher_subtype')}\n"
			f"Transaction Currency: {gl_entry.get('transaction_currency')}\n"
			f"Against Voucher Type: {gl_entry.get('against_voucher_type')}\n"
			f"Against Voucher: {gl_entry.get('against_voucher')}\n"
			f"Voucher Detail No: {gl_entry.get('voucher_detail_no')}\n"
			f"Transaction Exchange Rate: {gl_entry.get('transaction_exchange_rate')}\n"
			f"Debit Amount in Account Currency: {gl_entry.get('debit_in_account_currency')}\n"
			f"Debit Amount: {gl_entry.get('debit')}\n"
			f"Debit Amount in Transaction Currency: {gl_entry.get('debit_in_transaction_currency')}\n"
			f"Credit Amount in Account Currency: {gl_entry.get('credit_in_account_currency')}\n"
			f"Credit Amount: {gl_entry.get('credit')}\n"
			f"Credit Amount in Transaction Currency: {gl_entry.get('credit_in_transaction_currency')}\n"
			f"Cost Center: {gl_entry.get('cost_center')}\n"
			f"Project: {gl_entry.get('project')}\n"
			f"Finance Book: {gl_entry.get('finance_book')}\n"
			f"Company: {gl_entry.get('company')}\n"
			f"Is Opening: {gl_entry.get('is_opening')}\n"
			f"Is Advance: {gl_entry.get('is_advance')}\n"
			f"To Rename: {gl_entry.get('to_rename')}\n"
			f"Is Cancelled: {gl_entry.get('is_cancelled')}\n"
			f"Remarks: {gl_entry.get('remarks')}\n\n"
		)
		return chunk


def main():
	obj = GLEntryEmbedding()
	chunks = obj.make_all_embmedding()
