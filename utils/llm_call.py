from litellm import completion, RateLimitError
import os
import json
import time

LLM_MODEL = os.environ.get("LLM_MODEL", "mistral/mistral-large-latest")

# Fallback models to use if primary model fails
FALLBACK_MODELS = [
    "gpt-3.5-turbo",  # OpenAI fallback
    "claude-3-haiku-20240307",  # Anthropic fallback
]

def get_response_from_llm(prompt, max_retries=3):
    """
    Calls the LLM and returns the response with retry logic and fallback models.

    Args:
        prompt (str): The string to prompt the LLM with.
        max_retries (int): Maximum number of retries for rate limits

    Returns:
        str: The response from the LLM.
        
    Raises:
        Exception: If all models fail
    """
    models_to_try = [LLM_MODEL] + FALLBACK_MODELS
    last_error = None
    
    for model in models_to_try:
        for attempt in range(max_retries):
            try:
                response = completion(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    timeout=30,
                )
                return response.choices[0].message.content
            except RateLimitError as e:
                last_error = e
                wait_time = 2 ** attempt  # Exponential backoff
                if attempt < max_retries - 1:
                    print(f"Rate limited on {model}. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"Max retries exceeded for {model}. Trying fallback model...")
                    break
            except Exception as e:
                last_error = e
                print(f"Error with model {model}: {str(e)}. Trying fallback model...")
                break
    
    raise Exception(f"All LLM models failed. Last error: {str(last_error)}")


def parse_json_response(response):
    """
    Parse the JSON response from the LLM.
    
    Args:
        response (str): The raw response from the LLM
        
    Returns:
        dict: Parsed JSON response
        
    Raises:
        ValueError: If response is empty or invalid JSON
    """
    if not response or not response.strip():
        raise ValueError("Empty response from LLM")
        
    # Clean up the response
    cleaned_response = response.strip()
    
    # Remove any markdown code block markers
    if cleaned_response.startswith("```json"):
        cleaned_response = cleaned_response[7:]
    elif cleaned_response.startswith("```"):
        cleaned_response = cleaned_response[3:]
    if cleaned_response.endswith("```"):
        cleaned_response = cleaned_response[:-3]
    cleaned_response = cleaned_response.strip()
    
    try:
        # First try direct parsing
        return json.loads(cleaned_response)
    except json.JSONDecodeError:
        try:
            # If direct parsing fails, try to clean up special characters
            # Replace escaped quotes and normalize newlines
            cleaned_json = cleaned_response.replace('\\"', '"').replace('\\n', ' ').replace('\n', ' ')
            # Ensure quotes around keys and string values
            import re
            cleaned_json = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', cleaned_json)
            return json.loads(cleaned_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON response from LLM: {str(e)}\nResponse: {cleaned_response}")
