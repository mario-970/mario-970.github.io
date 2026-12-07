---
layout: page
title: 大模型技术日报
permalink: /operator-daily/
---

每日汇总算子内核、推理框架与训练框架的 release note、社区动态及 arXiv 论文。

{% for post in site.tags['大模型技术日报'] %}- [{{ post.date | date: "%Y-%m-%d" }}]({{ post.url }})
{% endfor %}
