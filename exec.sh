#!/bin/bash

# Script to convert nested git repositories to git submodules

echo "Finding all nested git repositories..."
echo "========================================"
echo ""

# Array to store repo info
declare -a repos
declare -a urls

# Find all nested .git directories (excluding the main one)
while IFS= read -r gitdir; do
    repo_path=$(dirname "$gitdir")
    repo_name=$(basename "$repo_path")
    
    echo "Found: $repo_path"
    
    # Get the remote URL
    cd "$repo_path" || continue
    url=$(git config --get remote.origin.url)
    cd - > /dev/null || exit
    
    if [ -n "$url" ]; then
        echo "  URL: $url"
        repos+=("$repo_path")
        urls+=("$url")
    else
        echo "  WARNING: No remote URL found for this repository!"
        echo "  You'll need to handle this one manually."
    fi
    echo ""
done < <(find . -name ".git" -type d -not -path "./.git")

# Check if we found any repos
if [ ${#repos[@]} -eq 0 ]; then
    echo "No nested repositories found!"
    exit 0
fi

echo "========================================"
echo "Found ${#repos[@]} nested repositories"
echo "========================================"
echo ""

# Ask for confirmation
read -p "Do you want to convert these to submodules? (y/n): " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Operation cancelled."
    exit 0
fi

echo ""
echo "Converting to submodules..."
echo "========================================"

# Process each repository
for i in "${!repos[@]}"; do
    repo="${repos[$i]}"
    url="${urls[$i]}"
    
    echo ""
    echo "Processing: $repo"
    echo "URL: $url"
    
    # Remove from git cache
    echo "  - Removing from git index..."
    git rm --cached -f "$repo" 2>&1 | grep -v "^rm" || true
    
    # Add as submodule
    echo "  - Adding as submodule..."
    if git submodule add "$url" "$repo" 2>&1; then
        echo "  ✓ Successfully converted to submodule"
    else
        echo "  ✗ Failed to add as submodule"
        echo "  You may need to handle this manually"
    fi
done

echo ""
echo "========================================"
echo "Done! Summary of actions:"
echo "========================================"
echo "- Converted ${#repos[@]} nested repositories to submodules"
echo ""
echo "Next steps:"
echo "1. Review the changes: git status"
echo "2. Commit the changes: git commit -m 'Convert nested repos to submodules'"
echo "3. Push to remote: git push"
echo ""
echo "Note: Collaborators will need to run:"
echo "  git submodule update --init --recursive"