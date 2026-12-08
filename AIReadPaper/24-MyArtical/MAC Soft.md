### Mac电脑相关

```bash
# dockdoor
brew install --cask dockdoor

# magpie
curl -fsSL https://usemagpie.ai/install.sh | sh

```

### 服务器公钥私钥

在本地的 ~/.ssh 存在

```bash
# 先测试一下本地有没有公钥
test -f ~/.ssh/id_ed25519.pub && echo "公钥已存在"
#####################################################
#如果连id都没有的话，就用
#ssh-keygen -t ed25519 -a 100 -f ~/.ssh/id_ed25519 -C "$(whoami)@$(hostname)"
#####################################################

# 如果本地没有pub的公钥，就用 ssh-keygen 生成一个 .pub
ssh-keygen -y -f ~/.ssh/id_ed25519 > ~/.ssh/id_ed25519.pub

# 显示本地公钥然后复制
cat ~/.ssh/id_ed25519.pub

#### 服务器上操作
mkdir -p /root/.ssh
chmod 700 /root/.ssh
touch /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys  # 创建服务器文件。然后粘贴进去
chown -R root:root /root/.ssh

cat >> /root/.ssh/authorized_keys <<'EOF'
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA... eilonxtxue@eilonxtxue
EOF
```
