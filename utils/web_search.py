import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from core.config import CSSSelectorList
from urllib.parse import urljoin

class WebSearcher:
    def __init__(self, llm, config):
        self.llm = llm
        self.config = config

    def web_search(self, query: str) -> str:
        """DuckDuckGo Search implementation"""
        try:
            print(f"  -> [Tool] Performing web search for: {query}")
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(query, max_results=5)]
                if not results:
                    return "No results found."
                formatted = []
                for r in results:
                    formatted.append(f"Title: {r['title']}\nSnippet: {r['body']}\nURL: {r['href']}")
                return "\n\n".join(formatted)
        except Exception as e:
            return f"Search Error: {str(e)}"

    def get_css_selectors_from_llm(self, html_skeleton: str, user_goal: str) -> list:
        """
        Intermediate LLM call to generate a list of CSS selectors based on the user's goal.
        """
        goal_text = user_goal if user_goal else "Extract the main meaningful article/content of the page."
        
        prompt = f"""
        Look at the following HTML skeleton:
        {html_skeleton}
        
        The user's goal is: {goal_text}
        
        Generate the best CSS selectors to extract this information. Use classes, IDs, or semantic tags.
        """
        
        try:
            # Using the .parse() method enforces Strict Structured Outputs
            response = self.llm.chat.completions.parse(
                # model="gpt-4o-mini",
                model=self.config.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert web scraper."},
                    {"role": "user", "content": prompt}
                ],
                response_format=CSSSelectorList,
                temperature=0.1
            )
            
            parsed_result = response.choices[0].message.parsed
            
            if parsed_result and parsed_result.queries:
                return parsed_result.queries
            return []
            
        except Exception as e:
            print(f"  -> [Tool] OpenAI Structured Output failed: {e}")
            return ["main", "article", ".content"] # Fallback
        
    def _format_links_to_markdown(self, element, base_url: str):
        """
        Helper method to convert <a> tags to Markdown [text](url) format inside a BeautifulSoup element.
        """
        for a in element.find_all('a'):
            href = a.get('href')
            # Skip empty links, javascript, or page anchor links
            if not href or href.startswith(('javascript:', 'mailto:', '#')):
                continue
            
            # Resolve relative URLs to absolute URLs (e.g. /pricing -> https://site.com/pricing)
            absolute_url = urljoin(base_url, href)
            link_text = a.get_text(strip=True)
            
            if link_text:
                # Replace the HTML tag with a plain text Markdown string
                a.replace_with(f"[{link_text}]({absolute_url})")

    def read_url(self, url: str, user_goal: str = "") -> str:
        """Fetch and parse webpage content using goal-oriented CSS selectors"""
        try:
            print(f"  -> [Tool] Reading URL: {url} | Goal: {user_goal}")
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/91.0  Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # Use the final URL after redirects as the base for relative links
            base_url = response.url 
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Safely extract the Title and H1
            page_title = soup.title.string.strip() if soup.title and soup.title.string else "No Title Found"
            h1_tag = soup.find('h1')
            page_h1 = h1_tag.get_text(strip=True) if h1_tag else "No H1 Found"
            
            # Clean out noise elements
            for el in soup(["script", "style", "nav", "footer", "header", "aside", "svg", "form"]):
                el.extract()
                
            # Create HTML structural skeleton (First ~4000 chars)
            # We do this before modifying links so the LLM still sees <a> classes and IDs
            html_skeleton = str(soup.body)[:4000] if soup.body else str(soup)[:4000]
            
            # Ask OpenAI for CSS selectors (Returns guaranteed List[str])
            queries = self.get_css_selectors_from_llm(html_skeleton, user_goal)
            print(f"  -> [Tool] OpenAI Generated Queries: {queries}")
            
            # Combine multiple queries into one CSS string
            combined_query = ", ".join([q for q in queries if q])
            
            selected_elements = []
            if combined_query:
                try:
                    selected_elements = soup.select(combined_query)
                except Exception as e:
                    print(f"  -> [Tool] Invalid CSS queries generated ({e}).")

            # # Extract text
            # if selected_elements:
            #     texts = [el.get_text(separator='\n', strip=True) for el in selected_elements]
            #     extracted_text = "\n\n---\n\n".join(texts)
            # else:
            #     print("  -> [Tool] Selectors found nothing. Falling back to whole body.")
            #     extracted_text = soup.get_text(separator='\n', strip=True)
            
            # Transform links and Extract text
            if selected_elements:
                texts = []
                for el in selected_elements:
                    # Convert <a> tags to [Text](URL) inline
                    self._format_links_to_markdown(el, base_url)
                    texts.append(el.get_text(separator='\n', strip=True))
                extracted_text = "\n\n---\n\n".join(texts)
            else:
                print("  -> [Tool] Selectors found nothing. Falling back to whole body.")
                self._format_links_to_markdown(soup, base_url)
                extracted_text = soup.get_text(separator='\n', strip=True)
            
            # Prepend Title and H1 to the final output
            final_output = f"PAGE TITLE: {page_title}\nMAIN HEADER (H1): {page_h1}\n\nEXTRACTED CONTENT:\n{extracted_text}"
            
            # Truncate to avoid context overflow
            max_chars = 15000
            if len(final_output) > max_chars:
                final_output = final_output[:max_chars] + "\n\n... [Content truncated due to length]"
                
            print(f"  -> [Tool] Final Output: {final_output}")
                
            return final_output
            
        except Exception as e:
            return f"Error reading URL: {str(e)}"
