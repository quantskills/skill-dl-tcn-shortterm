# skill-dl-tcn-shortterm

[简体中文](README.md)

## Overview

使用因果扩张 Temporal Convolutional Network 对沪深 A 股分钟线执行未来 1、2、3、5 个交易日的横截面收益排序研究，并以同数据、切分和预算的 LSTM 作为基准，生成可审计的数据、训练、速度和预测效果证据。用于运行或诊断 TCN 短线预测、核验感受野与因果卷积、PIT/walk-forward/purge/embargo、防止未来泄漏、比较 RankIC/Top 区域指标与训练吞吐，或判断研究模型是否达到冻结候选条件；不用于组合换手优化、券商连接、实盘交易或收益承诺。

## Usage

Read [SKILL.md](SKILL.md) before using this project. Keep the repository directory intact and follow the runtime-specific loader files included by the project.

## Scope and limitations

This is a QuantSkills community project. It is intended for research and education. Check the declared data sources, assumptions, parameters and limitations before use. It does not provide investment advice or guaranteed results.

## Maintainer

The repository contributors maintain the project. QuantSkills publication maintenance is performed by [abgyjaguo](https://github.com/abgyjaguo).

Reviewed source commit: `9411104d04dd2e03867d59f610f4f60d08eb3f40`

## Distribution and maintenance

This distribution uses [GPL-3.0-only](LICENSE). Third-party data and dependencies retain their own terms. The QuantSkills release is maintained by [abgyjaguo](https://github.com/abgyjaguo).

[Runtime instructions for Cursor, Claude Code, Codex, Hermes and OpenClaw](agents/portable-loader.md)
