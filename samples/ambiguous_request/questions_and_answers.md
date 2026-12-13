# Sample B: Ambiguous Request — Clarification, Search Plan & Approval

**Initial Input Request:** Engineer, Texas

**Data Source:** Live Gemini (gemini-3.5-flash-lite) + Live Adzuna Jobs API

## Step 1: Clarification Pause (interrupt())
Questions asked by agent:
1. What specific type of engineer are you looking for (e.g., Software, Mechanical, Civil)?
2. Do you have a specific city or region within Texas in mind?

**Recruiter Answer (Command(resume=...)):** Software Engineer, Austin, Senior

## Step 2: Search Plan & Human Approval (interrupt())
- **Proposed Title Variations:** ['Senior Software Engineer', 'Senior Software Developer']
- **Target Location / Country:** Austin, Texas (us)
- **Filters:** {'date_range_days': 30, 'experience': 'Senior', 'work_type': 'Any'}
- **Human Decision:** approve
