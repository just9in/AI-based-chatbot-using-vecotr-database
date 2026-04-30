#!/usr/bin/env python3
"""Test the Appshala RAG chat endpoint."""

import json
import sys
import requests


API_URL = "http://127.0.0.1:8000"


def test_health():
    """Test the health check endpoint."""
    print("=" * 60)
    print("Testing Health Check")
    print("=" * 60)
    try:
        response = requests.get(f"{API_URL}/", timeout=5)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        print()
        return response.status_code == 200
    except Exception as e:
        print(f"ERROR: {e}")
        print()
        return False


def test_chat(query: str, top_k: int = 3):
    """Send a query to the chat endpoint and display the answer."""
    print("=" * 60)
    print(f"Testing Chat with Query: '{query}'")
    print("=" * 60)
    try:
        payload = {"query": query, "top_k": top_k}
        response = requests.post(
            f"{API_URL}/chat",
            json=payload,
            timeout=120,
        )
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n✓ ANSWER:\n{data['answer']}\n")
            
            print(f"✓ SOURCES (top {len(data['sources'])} retrieved):")
            for i, src in enumerate(data["sources"], 1):
                print(f"\n  [{i}] Question: {src['question']}")
                print(f"      ID: {src['id']}")
                print(f"      Score: {src['score']:.3f}")
                print(f"      Text: {src['text'][:100]}...")
        else:
            print(f"ERROR Response: {response.text}")
            
        print()
        return response.status_code == 200
        
    except requests.exceptions.Timeout:
        print("ERROR: Request timed out. Is your Ollama endpoint reachable?")
        print(f"       (configured as: https://ollama.ubuntudevt65535.dpdns.org/api/generate)")
        print()
        return False
    except Exception as e:
        print(f"ERROR: {e}")
        print()
        return False


if __name__ == "__main__":
    # Test health first
    if not test_health():
        print("❌ Server is not responding. Start it with:")
        print("   python -m uvicorn appshala.main:app --host 127.0.0.1 --port 8000")
        sys.exit(1)
    
    # Interactive chat loop
    print("\n" + "=" * 60)
    print("Appshala Chat (type 'quit' or 'exit' to stop)")
    print("=" * 60 + "\n")
    
    while True:
        try:
            # Get user query
            query = input("🤔 Your question: ").strip()
            
            if query.lower() in ("quit", "exit", "q"):
                print("\n👋 Goodbye!")
                break
            
            if not query:
                print("⚠️  Please enter a question.\n")
                continue
            
            # Optional: get top_k
            top_k_input = input("   Top results [3]: ").strip()
            top_k = 3
            if top_k_input:
                try:
                    top_k = int(top_k_input)
                    if top_k < 1 or top_k > 10:
                        print("⚠️  Using default top_k=3 (range: 1-10)\n")
                        top_k = 3
                except ValueError:
                    print("⚠️  Using default top_k=3\n")
                    top_k = 3
            
            # Send query and display answer
            test_chat(query, top_k)
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")
