def run_train(self):
    """训练模式运行 (Outer: SAC, Inner: SAC)"""
    reward_history = []
    value_history = []
    steps_history = []
    sharpe_history = []
    self.logger.info(f"开始训练，共{self.args.train_episodes}轮 (Outer: SAC, Inner: SAC)")

    for ep in range(self.args.train_episodes):
        batch_len = self.env._shuffle()
        batch_pbar = tqdm(range(batch_len), desc=f"Epi{ep + 1}/{self.args.train_episodes}", leave=True)
        up = 0  # 记录完成episode次数
        # 下面是每个episode开始
        for i in batch_pbar:
            sign = None
            step = 0  # 记录outer_action持续的步数
            outer_state, inner_state, prev_weight, sign = self.env.reset()
            # outer_action应该建议窗口开始选哪几个投资，保持什么样的权重
            total_reward = 0.0
            done = False
            outer_action = None
            up += 1

            while not done:
                # 说明从t=0开始运行
                if outer_action is None:
                    if sign == 1:  # 针对不同市场，选择不同的投资标的，熊市选股更严格，数量更少，希望通过股票间价差规避市场下行风险
                        # 说明进入一个新窗口，需要更新outer_action，也就是说最多持续self.T步，之后还会因为市场切换，出现action调整
                        outer_action, outer_idx, _ = self.agent.select_bull_outer_action(outer_state,
                                                                                         deterministic=False)
                        # --- Inner action selection (with exploration) ---
                        action = self.agent.select_bull_inner_action(
                            inner_state, outer_action, outer_idx, prev_weight, deterministic=False
                        )

                        outer_prices, next_outer_state, next_inner_state, next_prev_weight, next_outer_action, reward, next_sign, done, info = self.env.step(
                            action, outer_action)
                        realtime_outer_action = next_outer_action
                        # --- Inner agent stores transition in replay buffer ---
                        self.agent.store_bull_inner_transition(
                            inner_state, outer_action, outer_idx, prev_weight,
                            action, reward, next_inner_state, done
                        )

                    else:
                        outer_action, outer_idx, _ = self.agent.select_bear_outer_action(outer_state,
                                                                                         deterministic=False)
                        # --- Inner action selection (with exploration) ---
                        action = self.agent.select_bear_inner_action(
                            inner_state, outer_action, outer_idx, prev_weight, deterministic=False
                        )

                        outer_prices, next_outer_state, next_inner_state, next_prev_weight, next_outer_action, reward, next_sign, done, info = self.env.step(
                            action, outer_action)
                        realtime_outer_action = next_outer_action

                        # --- Inner agent stores transition in replay buffer ---
                        self.agent.store_bear_inner_transition(
                            inner_state, outer_action, outer_idx, prev_weight,
                            action, reward, next_inner_state, done
                        )
                    step += 1

                else:
                    if sign == 1:
                        action = self.agent.select_bull_inner_action(
                            inner_state, realtime_outer_action, outer_idx, prev_weight, deterministic=False
                        )
                        next_outer_prices, next_outer_state, next_inner_state, next_prev_weight, next_outer_action, reward, next_sign, done, info = self.env.step(
                            action, realtime_outer_action)
                        realtime_outer_action = next_outer_action

                        # --- Inner agent stores transition in replay buffer ---
                        self.agent.store_bull_inner_transition(
                            inner_state, realtime_outer_action, outer_idx, prev_weight,
                            action, reward, next_inner_state, done
                        )
                    else:
                        action = self.agent.select_bear_inner_action(
                            inner_state, realtime_outer_action, outer_idx, prev_weight, deterministic=False
                        )
                        next_outer_prices, next_outer_state, next_inner_state, next_prev_weight, next_outer_action, reward, next_sign, done, info = self.env.step(
                            action, realtime_outer_action)
                        realtime_outer_action = next_outer_action

                        self.agent.store_bear_inner_transition(
                            inner_state, realtime_outer_action, outer_idx, prev_weight,
                            action, reward, next_inner_state, done
                        )
                    step += 1

                total_reward += reward.item()
                inner_state, prev_weight = next_inner_state, next_prev_weight

                # 超过最大投资时间步，或者出现了牛熊反转
                if step == self.T or (sign * next_sign == -1):
                    if sign == 1 and step >= 5:  # 如果没有满足最小时间窗口，不值得作为outer_action（较长期决策）
                        # Store the completed outer transition
                        self.agent.store_bull_outer_transition(
                            outer_state,
                            outer_action,  # 每次初始的建议资产组合
                            outer_prices,
                            step,  # 记录持续窗口天数, 用来计算策略产生的夏普率
                            next_outer_state,  # The next state
                            done  # Is the episode over
                        )
                    elif sign == -1 and step >= 5:
                        # Store the completed outer transition
                        self.agent.store_bear_outer_transition(
                            outer_state,
                            outer_action,  # 每次初始的建议资产组合
                            outer_prices,
                            step,  # 记录持续窗口天数, 用来计算策略产生的夏普率
                            next_outer_state,  # The next state
                            done  # Is the episode over
                        )

                    # Prepare for next outer step
                    outer_state = next_outer_state
                    outer_prices = next_outer_prices
                    sign = next_sign
                    step = 0
                    if sign == 1:
                        realtime_outer_action, outer_idx, _ = self.agent.select_bull_outer_action(outer_state,
                                                                                                  deterministic=False)
                    else:
                        realtime_outer_action, outer_idx, _ = self.agent.select_bear_outer_action(outer_state,
                                                                                                  deterministic=False)

            # --- Agent updates at the end of the episode --
            if up % 48 == 0:
                self.agent.bull_outer_update()
                self.agent.bear_outer_update()
                up = 0
            self.agent.bull_inner_update()
            self.agent.bear_inner_update()

            # --- Logging and history ---
            reward_history.append(total_reward)
            value_history.append(info['portfolio_value'].item())
            steps_history.append(step)
            final_portfolio_value = info['portfolio_value'].item()

            batch_pbar.set_postfix({
                'Ba': f"{i + 1}/{batch_len}",
                'Rew': f"{total_reward:.3f}",
                'Val': f"{final_portfolio_value:.4f}",
                'St': step
            })

        avg_reward = np.mean(reward_history[-batch_len:])
        avg_value = np.mean(value_history[-batch_len:])
        avg_steps = np.mean(steps_history[-batch_len:])
        self.logger.info(
            f"Episode {ep + 1:4d} | "
            f"Avg Reward : {avg_reward:7.2f} | "
            f"Avg Value: {avg_value:8.2f} | "
            f"Avg Steps: {avg_steps:.1f}"
        )

        model_path = os.path.join(self.dir_path, f'portfolio_model-{ep}.pth')
        self.agent.save_model(model_path)
        self.logger.info(f"模型已保存到: {model_path}")

    pic_path = os.path.join(self.dir_path, 'training_history.png')
    window_size = config.days
    smoothed_value_history = np.convolve(value_history, np.ones(window_size) / window_size, mode='valid')
    smoothed_epi = list(range(window_size, len(value_history) + 1))
    smoothed_reward_history = np.convolve(reward_history, np.ones(window_size) / window_size, mode='valid')
    smoothed_epi_reward = list(range(window_size, len(reward_history) + 1))

    plt.figure(figsize=(18, 6))
    plt.subplot(1, 3, 1)
    plt.plot(smoothed_epi, smoothed_value_history, label='Smoothed Portfolio Value')
    plt.title("Portfolio Value History")
    plt.xlabel("Batch")
    plt.legend()
    plt.subplot(1, 3, 2)
    plt.plot(smoothed_epi_reward, smoothed_reward_history, label='Raw Reward')
    plt.title("Reward History")
    plt.xlabel("Batch")
    plt.legend()
    plt.subplot(1, 3, 3)
    plt.plot(range(1, len(sharpe_history) + 1), sharpe_history, label='Smoothed Sharpe Ratio')
    plt.title("Outer Action Sharpe Ratio History")
    plt.xlabel("Outer Step")
    plt.legend()
    plt.tight_layout()
    plt.savefig(pic_path)
    plt.close()

    def step(self, action, outer_action):
        """执行动作并返回环境反馈"""
        # 这一步输入outer_action的建议，如果没有调整，则被记录
        # 表示开始决定的权重，这个权重是调整以后的权重
        weights = action.flatten()  # 动作向量（包含现金和股票权重）
        done = self.day + 1 >= self.episode_end_day
        change_ratio = self.ratio[:, self.day - 1]
        change_weights = change_ratio * self.prev_weights  # 计算开市价格变动导致实际的权重变化
        change_weights = change_weights / change_weights.sum()  # 归一化，此时为决策前的实际权重

        # 假设交易是瞬间成功的，得到t时刻开市到t+1时刻开市的价格收益波动
        # 保存t时刻开始的价值
        previous_value = self.portfolio_value
        # 投资组合新价值等于前一天权重变动之和
        new_value = previous_value * torch.sum(change_ratio * self.prev_weights)
        # 基于两次投资组合的价值变化，即在开市的时候，增持和减持产生的交易成本，action减去涨跌之后的实际价值权重
        transaction_cost = new_value * self.transaction_cost_pct * torch.sum(torch.abs(weights - change_weights))
        new_value = new_value - transaction_cost

        # === 奖励计算修改 ===
        # 计算内、外层动作在未来一天产生的对数收益
        future_price_change_ratio = self.ratio[:, self.day]
        # 用于计算夏普率的价格部分
        future_T_price = self.odj_price[:, self.day: self.day + self.outer_horizon + 1]

        log_return_inner = torch.log(torch.sum(future_price_change_ratio * weights) + 1e-8)
        log_return_outer = torch.log(torch.sum(future_price_change_ratio * outer_action) + 1e-8)

        # 新的奖励 = 内层对数收益 - 外层对数收益
        reward = log_return_inner - log_return_outer
        self.step_idx += 1

        # 更新状态
        self.portfolio_value = new_value
        self.prev_weights = weights.clone()  # 开盘决定的真实weights

        self.day += 1

        # 5. 获取下一个状态（GPU Tensor）
        next_outer_state = self.get_outer_state(self.day)
        next_inner_state = self.get_inner_state(self.day)
        if self.bull_score.iloc[self.day] >= 0.5:
            next_sign = 1
        else:
            next_sign = -1
        # 用来表示下一个时间步的outer_action, 当开盘价出现时，即可进行交易，outer_action也出现了
        next_outer_action = (self.ratio[:, self.day - 1] * outer_action) / (
                    self.ratio[:, self.day - 1] * outer_action).sum()
        # 记录信息
        date = self.get_current_date()
        info = {
            "portfolio_value": self.portfolio_value,
            "date": date,
            "transaction_cost": transaction_cost,
            "returns": reward,  # 返回新的差值奖励
            "actions": action,
            "outer_actions": outer_action,
        }

        return future_T_price, next_outer_state, next_inner_state, weights, next_outer_action, reward, next_sign, done, info