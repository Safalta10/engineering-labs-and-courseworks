"""
Simple Website Link Extractor Using BFS and DFS
-----------------------------------------------
A very simple console (terminal) program.

What it does:
1. Asks the user for a starting website URL.
2. Asks the user to choose BFS or DFS.
3. Extracts real hyperlinks from webpages using Requests and BeautifulSoup.
4. Uses a queue for BFS and a stack for DFS.
5. Visits a maximum of 5 pages on the same domain.
6. Displays the visited pages and extracted hyperlinks in the terminal.
"""

from collections import deque
from urllib.parse import urljoin, urldefrag, urlparse

import requests
from bs4 import BeautifulSoup


MAX_PAGES = 5  # Visit a maximum of 5 pages
TIMEOUT_SECONDS = 10


def is_valid_url(url):
    """Check that the URL starts with http/https and has a domain name."""
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and parsed.netloc != ""


def normalize_url(url):
    """Clean the URL by removing the #fragment part (helps avoid duplicates)."""
    clean_url, _fragment = urldefrag(url.strip())
    return clean_url


def get_domain(url):
    """Get the domain name from a URL (example: www.example.com)."""
    return urlparse(url).netloc.lower()


def same_site(url, allowed_domain):
    """
    Check if a URL belongs to the same site.

    This also allows www.example.com and example.com to match.
    This prevents a common bug where the crawler visits only 1 page
    because of a small domain difference.
    """
    domain = get_domain(url)
    if domain == allowed_domain:
        return True
    # Allow www. version and non-www version to be treated as same site.
    return domain == "www." + allowed_domain or allowed_domain == "www." + domain


def fetch_page(url):
    """Download a webpage and return (html_text, final_url)."""
    headers = {
        # A simple User-Agent helps some websites return normal HTML.
        "User-Agent": "Mozilla/5.0 (SimpleLinkExtractor/1.0; +https://example.com/bot-info)"
    }
    response = requests.get(url, headers=headers, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()  # Raise an error for bad responses (404, 500, etc.)

    # Only read HTML pages.
    content_type = response.headers.get("Content-Type", "").lower()
    if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
        return "", response.url

    return response.text, response.url


def extract_links(html, page_url):
    """Extract real hyperlinks (<a href=...>) from an HTML page."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    seen_on_page = set()

    for tag in soup.find_all("a", href=True):
        href = tag.get("href", "").strip()
        if not href:
            continue

        # Skip non-web links.
        lower_href = href.lower()
        if lower_href.startswith(("mailto:", "tel:", "javascript:")):
            continue
        if href.startswith("#"):
            continue

        # Convert relative links (like /about) to full links.
        full_url = urljoin(page_url, href)
        full_url = normalize_url(full_url)

        parsed = urlparse(full_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            continue

        # Remove duplicates from the same page.
        if full_url in seen_on_page:
            continue

        seen_on_page.add(full_url)
        links.append(full_url)

    return links


def crawl_website(start_url, method):
    """
    Crawl webpages using BFS or DFS.

    BFS uses a queue (deque): first in, first out (FIFO).
    DFS uses a stack (list):  last in, first out (LIFO).
    """
    start_url = normalize_url(start_url)
    start_domain = get_domain(start_url)

    visited = set()          # Pages we have already visited (no duplicates)
    seen_links = set()       # All unique links we found
    visited_pages = []       # Visited pages in order (for display)
    extracted_links = []     # Unique extracted links in order (for display)

    # Choose the data structure based on the selected method.
    if method == "BFS":
        frontier = deque([start_url])  # QUEUE for BFS (FIFO)
    else:
        frontier = [start_url]         # STACK for DFS (LIFO)

    scheduled = {start_url}  # URLs already waiting in the queue/stack

    while frontier and len(visited_pages) < MAX_PAGES:
        # BFS: take from the LEFT (front of the queue) -> FIFO
        # DFS: take from the RIGHT (top of the stack)  -> LIFO
        if method == "BFS":
            current_url = frontier.popleft()
        else:
            current_url = frontier.pop()

        # Skip if already visited.
        if current_url in visited:
            continue

        # Stay on the same site/domain only.
        if not same_site(current_url, start_domain):
            continue

        try:
            html, final_url = fetch_page(current_url)
            final_url = normalize_url(final_url)

            # If the website redirected us, use the final page's domain rule too.
            # (This helps when example.com redirects to www.example.com)
            if len(visited_pages) == 0 and final_url:
                final_domain = get_domain(final_url)
                if same_site(final_url, start_domain):
                    start_domain = final_domain

            # Decide which URL to show/record.
            page_to_show = final_url if final_url else current_url

            # Skip if this page (after redirect) was already visited/recorded.
            if page_to_show in visited or page_to_show in visited_pages:
                visited.add(current_url)
                if final_url:
                    visited.add(final_url)
                continue

            # Mark as visited.
            visited.add(current_url)
            if final_url:
                visited.add(final_url)

            # Record this page in visiting order.
            visited_pages.append(page_to_show)
            page_number = len(visited_pages)
            print(f"\nVisiting page {page_number}: {page_to_show}")

            # If the page is not HTML (like a PDF), skip link extraction.
            if not html:
                print("  Skipped: this is not an HTML page.")
                continue

            # Extract real hyperlinks from the page.
            links = extract_links(html, final_url)
            print(f"  Found {len(links)} link(s) on this page.")

            # Save unique extracted links and also schedule same-site pages to visit.
            added_to_frontier = 0
            for link in links:
                if link not in seen_links:
                    seen_links.add(link)
                    extracted_links.append(link)

                # Only visit links that are on the same site and not seen before.
                # (Also skip pages that look like files, e.g. .jpg/.pdf, to avoid wasting visits)
                if (
                    link not in visited
                    and link not in scheduled
                    and same_site(link, start_domain)
                ):
                    lower = link.lower()
                    if lower.endswith((".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".pdf", ".zip", ".mp4", ".mp3")):
                        continue
                    frontier.append(link)  # BFS: add to back of queue, DFS: add to top of stack
                    scheduled.add(link)
                    added_to_frontier += 1

            print(f"  Added {added_to_frontier} same-site link(s) to the {'queue' if method == 'BFS' else 'stack'}.")

        except requests.exceptions.RequestException as error:
            # Handle network/HTTP errors and continue with the next page.
            visited.add(current_url)
            if current_url not in visited_pages:
                visited_pages.append(current_url)
            print(f"  Error visiting page: {error}")

        except Exception as error:
            # Catch any unexpected error so the program does not crash.
            visited.add(current_url)
            if current_url not in visited_pages:
                visited_pages.append(current_url)
            print(f"  Unexpected error: {error}")

    return visited_pages, extracted_links


def get_start_url():
    """Ask the user for a starting URL and make sure it is valid."""
    while True:
        url = input("Enter a starting website URL: ").strip()

        # If the user forgets https://, add it automatically.
        if url and not urlparse(url).scheme:
            url = "https://" + url
            print(f"Using: {url}")

        if is_valid_url(url):
            return normalize_url(url)

        print("Invalid URL. Please enter a full URL like https://example.com\n")


def get_method():
    """Ask the user to choose BFS or DFS."""
    while True:
        choice = input("Choose method (BFS or DFS): ").strip().upper()
        if choice in ("BFS", "DFS"):
            return choice
        print("Please type BFS or DFS.\n")


def main():
    """Main function: run the simple console program."""
    print("=" * 60)
    print("Simple Website Link Extractor Using BFS and DFS")
    print("=" * 60)
    print("This program visits up to 5 pages on the same domain.")
    print("It extracts real hyperlinks from the webpages.")
    print("BFS uses a QUEUE (FIFO). DFS uses a STACK (LIFO).")

    # Keep looping so the user can run again without restarting the program.
    while True:
        print("\n" + "-" * 60)
        print("NEW SEARCH")
        print("-" * 60)

        start_url = get_start_url()
        method = get_method()

        print("\n----------------------------------------")
        print(f"Method selected: {method}")
        print(f"Starting URL: {start_url}")
        print("Crawling started...")
        print("----------------------------------------")

        visited_pages, extracted_links = crawl_website(start_url, method)

        # Display visited pages (this shows the visiting order).
        print("\n========================================")
        print("VISITED PAGES (VISITING ORDER)")
        print("========================================")
        if visited_pages:
            for i, page in enumerate(visited_pages, start=1):
                print(f"{i}. {page}")
        else:
            print("No pages were visited.")

        # Display extracted hyperlinks.
        print("\n========================================")
        print("EXTRACTED HYPERLINKS")
        print("========================================")
        if extracted_links:
            for i, link in enumerate(extracted_links, start=1):
                print(f"{i}. {link}")
        else:
            print("No hyperlinks were found.")

        print("\n----------------------------------------")
        print(f"Total pages visited: {len(visited_pages)}")
        print(f"Total hyperlinks extracted: {len(extracted_links)}")
        print("Done.")

        # Ask the user if they want to go back and run another search.
        again = input("\nPress A to run another search, or press Enter to exit: ").strip().lower()
        if again != "a":
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
