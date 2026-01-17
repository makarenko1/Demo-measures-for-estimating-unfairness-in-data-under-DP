"""
openai_integration.py - OpenAI ChatGPT Integration

Handles communication with OpenAI's ChatGPT API for generating explanations.
Analyzes problematic tuples to find patterns and common characteristics.
"""

from typing import Optional
import os

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def get_openai_client(api_key: Optional[str] = None) -> Optional[OpenAI]:
    """
    Get OpenAI client using provided key or environment variable
    
    Args:
        api_key: Optional API key (takes precedence over environment variable)
        
    Returns:
        OpenAI client or None if no key available
    """
    key = api_key or os.getenv("OPENAI_API_KEY")
    
    if not key:
        return None
    
    if OpenAI is None:
        raise ImportError("openai package not installed. Install with: pip install openai")
    
    return OpenAI(api_key=key)


def analyze_unfair_tuples(
    tuples: list[dict],
    dataset_shape: tuple[int, int],
    criteria_description: str,
    api_key: Optional[str] = None,
    top_n: int = 100,
) -> str:
    """
    Use ChatGPT to analyze unfair tuples and find patterns
    
    Sends the top N problematic tuples to ChatGPT and asks it to:
    1. Identify common characteristics
    2. Find clustering/grouping patterns
    3. Explain what these tuples have in common
    
    Args:
        tuples: List of problematic tuples (dicts with column names as keys)
        dataset_shape: (rows, columns) tuple of full dataset
        criteria_description: Human-readable description of the fairness criterion
        api_key: OpenAI API key
        top_n: Number of tuples to analyze
        
    Returns:
        String explanation of patterns found in unfair tuples
    """
    client = get_openai_client(api_key)
    
    if not client:
        return "Explanation unavailable: OpenAI API key not provided. Set OPENAI_API_KEY environment variable or provide key in request."
    
    # Limit tuples to top_n
    analyzed_tuples = tuples[:top_n]
    
    # Format tuples as readable text
    tuples_text = "\n".join([
        f"Tuple {i+1}: {', '.join(f'{k}: {v}' for k, v in t.items())}"
        for i, t in enumerate(analyzed_tuples[:20])  # Show first 20 for context
    ])
    
    if len(analyzed_tuples) > 20:
        tuples_text += f"\n... and {len(analyzed_tuples) - 20} more tuples with similar patterns"
    
    # Build the prompt for ChatGPT
    prompt = f"""
I have identified {len(analyzed_tuples)} tuples from a dataset of {dataset_shape[0]} rows and {dataset_shape[1]} columns that violate a fairness criterion.

Fairness Criterion: {criteria_description}

Here are some examples of these problematic tuples:
{tuples_text}

Please analyze these tuples and:
1. Identify the key characteristics and attributes they have in common
2. Describe any clustering or grouping patterns you observe
3. Explain what makes these tuples unfair regarding the given criterion
4. Suggest what might be done to make them fair

Provide a concise, actionable explanation (2-3 paragraphs) that a data scientist could use to understand and address the unfairness.
"""
    
    try:
        message = client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        # Extract text from response
        if hasattr(message, 'content') and message.content:
            if isinstance(message.content, list) and len(message.content) > 0:
                return message.content[0].text
            elif isinstance(message.content, str):
                return message.content
        
        return "Could not parse ChatGPT response"
        
    except Exception as e:
        return f"Error communicating with ChatGPT: {str(e)}"


def analyze_unfair_tuples_gpt4(
    tuples: list[dict],
    dataset_shape: tuple[int, int],
    criteria_description: str,
    api_key: Optional[str] = None,
    top_n: int = 100,
) -> str:
    """
    Alternative version using OpenAI's GPT-4 API (instead of Anthropic)
    
    Args:
        tuples: List of problematic tuples
        dataset_shape: Dataset dimensions
        criteria_description: Fairness criterion description
        api_key: OpenAI API key
        top_n: Number of tuples to analyze
        
    Returns:
        String explanation of patterns found
    """
    client = get_openai_client(api_key)
    
    if not client:
        return "Explanation unavailable: OpenAI API key not provided."
    
    # Limit tuples to top_n
    analyzed_tuples = tuples[:top_n]
    
    # Format tuples as readable text
    tuples_text = "\n".join([
        f"Tuple {i+1}: {', '.join(f'{k}: {v}' for k, v in t.items())}"
        for i, t in enumerate(analyzed_tuples[:20])
    ])
    
    if len(analyzed_tuples) > 20:
        tuples_text += f"\n... and {len(analyzed_tuples) - 20} more tuples"
    
    prompt = f"""
I have {len(analyzed_tuples)} tuples from a dataset of {dataset_shape[0]} rows that violate this fairness criterion:
{criteria_description}

Examples of problematic tuples:
{tuples_text}

What do these tuples have in common? Find clustering patterns and explain the unfairness in 2-3 paragraphs.
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=1024,
            temperature=0.5
        )
        
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content
        
        return "Could not parse response"
        
    except Exception as e:
        return f"Error with ChatGPT: {str(e)}"
