import asyncio
import json
import frappe
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM


def get_accounts_chunks():
	accounts_data = frappe.db.sql("select * from `tabAccount`", as_dict=True)
	ignore_keys = [
		"_user_tags",
		"_comments",
		"_assign",
		"_liked_by",
	]

	account_text_chunk = ""
	for account in accounts_data:
		account = dict(account)
		for key, value in account.items():
			if key in ignore_keys:
				continue

			account_text_chunk += f"{key}: {value}\n  "
		account_text_chunk += "\n\n"
	print("chunked accounts data:", account_text_chunk[:500])
	return account_text_chunk


def create_accounts_prompt(user_question, accounts_data):
	"""
	Create a structured prompt for the AI model.
	"""
	template = """
	You are an expert accounting assistant. Based on the following chart of accounts data,
	please answer the user's question accurately and concisely.
	Chart of Accounts Data:
	{accounts_data}
	User Question: {question}
	Please provide a clear, structured response based on the account information provided above.
	If the question cannot be answered from the available data, please state that clearly.
	"""

	prompt = ChatPromptTemplate.from_template(template)
	return prompt.format(accounts_data=accounts_data, question=user_question)


@frappe.whitelist()
def ask_chart_of_accounts(prompt=""):
	if not prompt or not prompt.strip():
		prompt = "What are the accounts in the chart of accounts?"

	accounts_data = get_accounts_chunks()
	print("loading model")
	try:
		model = OllamaLLM(model="tinyllama")
	except Exception as e:
		frappe.log_error(f"Error initializing AI model: {str(e)}", "ask_chart_of_accounts")
		return {"success": False, "message": "AI service is currently unavailable.", "ai_response": None}
	print(model)

	formatted_prompt = create_accounts_prompt(prompt, accounts_data)
	# print(formatted_prompt)
	# Get AI response
	try:
		print("invoking model")
		ai_response = model.invoke(formatted_prompt)
		print("AI response received", ai_response[:500])  # Log only the first 500 characters for brevity
	except Exception as e:
		frappe.log_error("ask_chart_of_accounts", json.dumps(e))
		return {
			"success": False,
			"message": "Failed to get AI response.",
			"ai_response": None,
			"raw_data": accounts_data,  # Fallback to raw data
		}

	return {
		"success": True,
		"message": "Query processed successfully",
		"ai_response": ai_response,
		"prompt_used": prompt,
		"accounts_count": len(accounts_data.split("\n")) if accounts_data else 0,
	}


@frappe.whitelist()
def get_accounts_summary():
	"""
	Get a quick summary of the chart of accounts without AI processing.
	Useful for performance-sensitive scenarios.
	"""
	try:
		accounts_data = frappe.db.sql(
			"""
			SELECT 
				account_name, 
				account_type, 
				parent_account, 
				is_group, 
				account_number 
			FROM `tabAccount` 
			WHERE disabled = 0
			ORDER BY account_number, account_name
		""",
			as_dict=True,
		)

		if not accounts_data:
			return {"success": False, "message": "No accounts found"}

		# Group by account type
		grouped_accounts = {}
		for account in accounts_data:
			acc_type = account.get("account_type", "Other")
			if acc_type not in grouped_accounts:
				grouped_accounts[acc_type] = []
			grouped_accounts[acc_type].append(account)

		return {
			"success": True,
			"total_accounts": len(accounts_data),
			"accounts_by_type": grouped_accounts,
			"account_types": list(grouped_accounts.keys()),
		}

	except Exception as e:
		frappe.log_error(f"Error in get_accounts_summary: {str(e)}", "get_accounts_summary")
		return {"success": False, "message": "Error retrieving account summary"}
