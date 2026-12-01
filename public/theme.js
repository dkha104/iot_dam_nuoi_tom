// Đặt giao diện sáng/tối TRƯỚC khi trang vẽ, để không bị nháy màu khi tải.
// Mặc định là giao diện sáng (giữ màu như bản cũ); lựa chọn của người dùng lưu trong trình duyệt.
(function () {
  var theme = 'light';
  try {
    theme = localStorage.getItem('aotom-theme') === 'dark' ? 'dark' : 'light';
  } catch (e) {
    // Trình duyệt chặn localStorage: dùng giao diện sáng.
  }
  document.documentElement.dataset.theme = theme;
})();
