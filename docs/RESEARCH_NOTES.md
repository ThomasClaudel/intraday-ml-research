The project consistented of a Research, Pipeline Creation, and Conclusion phase

Research

- Going through research papers, understanding different SOTA architectures/methods, making notes on their respective use case/results, and finally creating design option tree (DOTs) in which core decisions are made. 

- Subsequently, I'm looking to find out the following: Are there technical indicators which in a general context provide better information for my models than others? I create the feature frequency count


# It would be very helpful to get the profitability analysis 


Pipeline Creation

- The pipeline can be divided into 5 steps:
1. Data acquisition
2. Asset selection
- Where is market inefficiency the highest, when looking at mid-frequency trading? I basically considered asset classes throughout all asset classes (), took at least four notable ones from each, and used the following self-crafted formula to determine on average the accuracy required to become profitable. Subsequently, the most inefficient assets (that is, least accuracy required) turned out to be BTCUSD, ETHUSD, and ... They each required accuracies roughly equal to 54%, which made this a target
3. Feature Selection
4. Model training
5. Model selection and ensemble selection
6. Meta model creation and testing

Conclusion

- Going throughout the dashboard and implementing several strategies, it becomes apparent that the spread cost whipes out most of revenues.

- The models were primarily optimized to be able to distinguish between an up and downward movement. While they received impressive accuracy and AUC metrics, theey are not closely enough aligned with necessary metrics such as Returns, Sharpe Ratio, and Maximum Drawdown. It is therefore recommended that future analysis looks into
