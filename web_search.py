from ddgs import DDGS


class WebSearchService:

    async def search(self, query: str) -> str:
        try:
            print(f"\n🔍 SEARCH QUERY: {query}")

            with DDGS() as ddgs:
                results = list(
                    ddgs.text(
                        query,
                        max_results=5
                    )
                )

            print(f"📊 Results Found: {len(results)}")

            if not results:
                print("❌ No search results found")
                return ""

            context_parts = []

            for idx, r in enumerate(results, start=1):

                title = r.get("title", "")
                body = r.get("body", "")
                url = (
                    r.get("href")
                    or r.get("url")
                    or r.get("link")
                    or ""
                )

                context_parts.append(
                    f"""
RESULT {idx}

Title:
{title}

Content:
{body}

Source:
{url}
"""
                )

            context = "\n\n".join(context_parts)

            print("=" * 80)
            print("🌐 WEB CONTEXT")
            print(context[:1500])
            print("=" * 80)

            print(f"✅ WEB CONTEXT LENGTH: {len(context)}")

            return context

        except Exception as e:
            print(f"❌ WEB SEARCH ERROR: {repr(e)}")
            return ""