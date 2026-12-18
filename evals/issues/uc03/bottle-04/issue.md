# Dấu + trong query string không được đổi thành dấu cách

Form tìm kiếm gửi bằng GET: `/search?q=hello+world`. Trong handler, `request.query.q` trả về
`"hello+world"` thay vì `"hello world"`. Tên tham số thì đúng (`a+b=1` cho key `"a b"`),
chỉ giá trị bị sai. Form gửi bằng POST urlencoded cũng bị.
