# yuanbaopeng.com

袁宝鹏的工程手记，<https://www.yuanbaopeng.com>。Jekyll 站点，由 GitHub Pages 从 `master` 分支直接构建。

## 本地预览

需要 Ruby 3.x 和 Bundler。`Gemfile` 把 `github-pages` 固定在线上正在用的版本（见 <https://pages.github.com/versions.json>），本地构建结果与线上一致。

```sh
bundle install
bundle exec jekyll serve          # http://localhost:4000
```

提交前检查：

```sh
bundle exec jekyll build
bundle exec ruby scripts/check-site.rb
```

`check-site.rb` 会检查文章的 front matter、`_data/selected_posts.yml` 里的 slug、站内链接与锚点、每页的标题和描述、图片的 alt，以及 `feed.xml`、`sitemap.xml`。加上 `--external` 还会请求一遍外部链接。同样的检查在每个 pull request 上自动运行（`.github/workflows/build.yml`）。

## 目录

| 路径 | 内容 |
| --- | --- |
| `_posts/` | 文章，显示在「文章」页 |
| `_data/selected_posts.yml` | 首页「从这几篇读起」 |
| `_data/questions.yml` | 首页「最近在想」和「此刻」页 |
| `_layouts/`、`_includes/`、`assets/main.scss` | 版式与样式 |
| `scripts/` | `check-site.rb` 检查，`build-sites.mjs` 把 `_site` 打包成单文件 Worker |

## 写一篇文章

在 `_posts/` 下新建 `YYYY-MM-DD-slug.md`：

```yaml
---
title: "标题"
date: 2026-08-28 20:00:00 +0800
description: 一两句话的摘要，用于列表、搜索结果和 RSS。
categories: AI-Infra        # 可选；会成为 URL 的一部分，发布后不要改
tags: [训练平台, 调度]
reading_time: 16            # 可选，分钟
mathjax: true               # 可选，正文里有公式时打开
---
```

- 新文章的 slug 用英文，URL 更干净。旧文章的中文文件名和 `categories` 决定了它们现在的地址，不要改。
- 正文小标题从 `##` 开始，`#` 留给页面标题。
- 公式用 `$$ ... $$`（独立成行）或 `$ ... $`（行内），并在 front matter 里写 `mathjax: true`。

## 部署

推送到 `master` 后，GitHub Pages 自动构建并发布到 `www.yuanbaopeng.com`（`CNAME`）。GitHub Pages 用自己的 gem 版本构建，不读取 `Gemfile.lock`，也只支持它白名单里的插件，所以不要加自定义插件。
