import { compareSemVer, parseSemVer } from "./semver";

export const GITHUB_REPOSITORY = "csehatt741/SportsAIStudio";

export interface GitHubReleaseAsset {
  name: string;
  browser_download_url: string;
  size: number;
}

export interface GitHubRelease {
  tag_name: string;
  name: string;
  body: string | null;
  draft: boolean;
  prerelease: boolean;
  html_url: string;
  published_at: string | null;
  assets: GitHubReleaseAsset[];
}

export interface TaggedRelease {
  version: string;
  tag: string;
  release: GitHubRelease;
}

export async function fetchLatestReleaseByPrefix(
  tagPrefix: "app-v" | "launcher-v",
  repository = GITHUB_REPOSITORY,
): Promise<TaggedRelease | null> {
  const url = `https://api.github.com/repos/${repository}/releases?per_page=50`;
  const response = await fetch(url, {
    headers: {
      Accept: "application/vnd.github+json",
      "User-Agent": "SportsAIStudio-Launcher",
    },
  });

  if (!response.ok) {
    throw new Error(`GitHub Releases API returned HTTP ${response.status}`);
  }

  const releases = (await response.json()) as GitHubRelease[];
  const matching: TaggedRelease[] = [];

  for (const release of releases) {
    if (release.draft || release.prerelease) continue;
    if (!release.tag_name.startsWith(tagPrefix)) continue;

    const version = release.tag_name.slice(tagPrefix.length);
    if (!parseSemVer(version)) continue;

    matching.push({
      version,
      tag: release.tag_name,
      release,
    });
  }

  if (matching.length === 0) {
    return null;
  }

  matching.sort((a, b) => compareSemVer(b.version, a.version));
  return matching[0];
}

export async function fetchReleaseByTag(
  tag: string,
  repository = GITHUB_REPOSITORY,
  signal?: AbortSignal,
): Promise<GitHubRelease> {
  const url = `https://api.github.com/repos/${repository}/releases/tags/${encodeURIComponent(tag)}`;
  const response = await fetch(url, {
    headers: {
      Accept: "application/vnd.github+json",
      "User-Agent": "SportsAIStudio-Launcher",
    },
    signal,
  });

  if (!response.ok) {
    let detail = "";
    try {
      const body = (await response.json()) as { message?: unknown };
      if (typeof body.message === "string" && body.message) {
        detail = `: ${body.message}`;
      }
    } catch {
      // Ignore non-JSON error bodies
    }
    throw new Error(`GitHub request failed (${response.status})${detail}`);
  }

  return (await response.json()) as GitHubRelease;
}
