# obsidian_bk

备份文件设置

> 2.84 C@U.YZ qeo:/ 08/03 Obsidian邪修用法，免费云同步，AI，手机端，进阶技巧 这两年我换了 N 个笔记工具，最终我还是选择了 Obsidian。 我有三个必须使用Obsidian理由，1.数据安全。2. 界面丝滑流畅 3. 跟AI工具绝配。 # AI # AI新星计划 # 笔记 # 学习 # 计算机  https://v.douyin.com/KVUGmSZuj3A/ 复制此链接，打开Dou音搜索，直接观看视频！

## 已安装的第三方插件

| 插件                         | 版本     | 作用                            | 有本地配置    |
| -------------------------- | ------ | ----------------------------- | -------- |
| Git                        | 2.39.0 | Git 版本控制、自动提交与同步              | 否（见下文说明） |
| Custom Attachment Location | 11.6.1 | 用变量自定义附件（图片）存放位置与命名           | 是        |
| Linter                     | 1.32.0 | 保存时自动格式化笔记                    | 是        |
| Agent Client               | 0.12.0 | 在库内直接和 Claude Code 等 agent 对话 | 是        |
| Code Styler                | 1.1.7  | 自定义代码块、行内代码的样式                | 否（默认）    |
| Live PDF Preview           | 1.3.4  | 实时 PDF 预览与导出                  | 否（默认）    |
| Style Settings             | 1.0.9  | 调整主题、插件、CSS 片段的变量             | 空        |

启用顺序记录在 `.obsidian/community-plugins.json`，插件本体在 `.obsidian/plugins/` 下，配置在各插件目录的 `data.json` 里。

## 各插件的关键设置

### 1. Git

两个比较重要的设置：

- **Auto commit-and-sync interval (minutes)**：`1`
- **Auto commit-and-sync after stopping file edits**：开启

![](assets/README/file-20251122232152341.png)

![](assets/README/file-20251122232208291.png)

实际效果：停止编辑 1 分钟后自动 commit + push，提交信息形如 `auto: 2026-12-14 14:25 文件变更（166 个文件）`。

> 注意：`.obsidian/plugins/obsidian-git/` 下目前没有 `data.json`，这两项设置没有被同步进仓库，换设备后需要在插件设置里重新勾选。

### 2. Custom Attachment Location

设置复制的图片保存位置，比较重要～

![](assets/README/file-20251122232245754.png)

当前实际配置：

- 附件目录：`./assets/${noteFileName}`（每篇笔记一个同名子目录）
- 文件名模板：`file-${date:...YYYYMMDDHHmmssSSS}`
- Markdown 链接格式：`assets/${noteFileName}/${generatedAttachmentFileName}`
- 重命名笔记时同步重命名附件文件夹（`shouldRenameAttachmentFolder`）
- 特殊字符（`#^[]|*\\<>:?/`）替换为 `-`
- 空目录连同空的上级目录一起删除
- 不自动删除孤立附件（`shouldDeleteOrphanAttachments: false`），避免误删

### 3. Linter

保存时自动格式化（`lintOnSave: true`，文件内容变化时不触发）。

开启的规则：

- `consecutive-blank-lines`：去掉连续空行（这也是"搜索空行"那张图的效果）
- `heading-blank-lines`：标题上下留空行，YAML 后留空行
- `empty-line-around-blockquotes`：引用块前后留空行
- `line-break-at-document-end`：文件末尾保留一个换行
- `remove-empty-lines-between-list-markers-and-checklists`：列表项与勾选框之间不留空行
- `remove-multiple-blank-lines-on-paste`：粘贴时压缩多余空行
- `compact-yaml`：YAML 内不保留多余换行
- `emphasis-style` / `strong-style` / `unordered-list-style`：统一为 `consistent`（以首次出现为准）

搜索空行：
![](assets/README/file-20260517145419559.png)
![](assets/README/file-20260517145447970.png)

### 4. Agent Client

- 默认 agent：Claude Code，命令指向 `~/.workbuddy/bin/claude-agent-acp`
- Node 路径：`~/.workbuddy/binaries/node/versions/22.22.2-6/bin/node`
- 自动附带当前笔记（`autoMentionActiveNote`），并展开 wikilink 引用的上下文（`expandWikilinkContext`）
- 提示词注入开启 LaTeX / wikilink / 表格识别
- 不自动放行权限（`autoAllowPermissions: false`），工具调用需要手动确认
- 会话面板在右侧标签页，回车发送
- 聊天记录导出目录：`Agent Client/`，文件名 `agent_client_{date}_{time}`

## 其它相关设置

- `app.json`：使用 Markdown 链接（相对路径）、关闭可读行宽、显示行号、严格换行、Tab 为 4 空格、关闭拼写检查
- `appearance.json`：主题 AnuPpuccin，正文字号 13，强调色 `#b9cedf`，中文字体 PingFang TC；启用 CSS 片段：colored-text、tag-pills、center-images、workbuddy-reading 等 10 个
- `.gitignore`：忽略 `workspace.json`、`.DS_Store`、所有 PDF 与 PPTX 原件（PPTX 通过 `tools/pptx/sync_pptx.py` 拆包存入 `assets/*_pptx/`），而 `.obsidian/plugins/*/data.json` 是纳入版本库的
